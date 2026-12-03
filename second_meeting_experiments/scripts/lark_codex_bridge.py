#!/usr/bin/env python3
"""Bridge Lark IM events to non-interactive Codex CLI runs.

This is intentionally a small local daemon:
  - listens to im.message.receive_v1 through lark-cli event consume;
  - accepts messages from an allowlist only;
  - requires a command prefix by default;
  - runs one Codex request at a time;
  - replies to the source message with the final Codex response.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import queue
import signal
import subprocess
import tempfile
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any


NODE_BIN = os.environ.get("CADM_NODE_BIN", "/usr/bin")
DEFAULT_WORKDIR = "/home/dynasty/CADM"
DEFAULT_STATE = "/mnt/data2/dynasty/CADM_logs/lark_codex_bridge/state.json"
DEFAULT_LOG_DIR = "/mnt/data2/dynasty/CADM_logs/lark_codex_bridge"
MAX_LARK_TEXT = 3500


def build_env() -> dict[str, str]:
    env = dict(os.environ)
    env["PATH"] = NODE_BIN + os.pathsep + env.get("PATH", "")
    env["LARKSUITE_CLI_NO_UPDATE_NOTIFIER"] = "1"
    env["LARKSUITE_CLI_NO_SKILLS_NOTIFIER"] = "1"
    return env


def now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def log(message: str) -> None:
    print(f"[{now()}] {message}", flush=True)


def run_capture(cmd: list[str], *, env: dict[str, str], timeout: int = 30) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout,
        check=False,
    )


def parse_json_output(proc: subprocess.CompletedProcess[str]) -> dict[str, Any]:
    raw = proc.stdout.strip() or proc.stderr.strip()
    if not raw:
        raise RuntimeError(f"empty output from command: {' '.join(proc.args)}")
    return json.loads(raw)


def current_user_open_id(env: dict[str, str]) -> str | None:
    proc = run_capture(["lark-cli", "whoami"], env=env, timeout=20)
    if proc.returncode != 0:
        return None
    try:
        data = parse_json_output(proc)
    except Exception:
        return None
    return (data.get("onBehalfOf") or {}).get("openId")


class State:
    def __init__(self, path: str, max_items: int = 1000) -> None:
        self.path = Path(path)
        self.max_items = max_items
        self._lock = threading.Lock()
        self._items: deque[str] = deque()
        self._set: set[str] = set()
        self._meta: dict[str, Any] = {}
        self.load()

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self._meta = dict(data.get("metadata", {}))
            for item in data.get("processed", [])[-self.max_items :]:
                if item not in self._set:
                    self._items.append(item)
                    self._set.add(item)
        except Exception as exc:
            log(f"state load failed: {exc}")

    def _save_locked(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(
                {"processed": list(self._items), "metadata": self._meta},
                ensure_ascii=False,
                indent=1,
            ),
            encoding="utf-8",
        )
        tmp.replace(self.path)

    def contains(self, item: str) -> bool:
        with self._lock:
            return item in self._set

    def add(self, item: str) -> None:
        with self._lock:
            if item in self._set:
                return
            self._items.append(item)
            self._set.add(item)
            while len(self._items) > self.max_items:
                old = self._items.popleft()
                self._set.discard(old)
            self._save_locked()

    def get_meta(self, key: str, default: Any = None) -> Any:
        with self._lock:
            return self._meta.get(key, default)

    def set_meta(self, key: str, value: Any) -> None:
        with self._lock:
            if value is None:
                self._meta.pop(key, None)
            else:
                self._meta[key] = value
            self._save_locked()


class LarkClient:
    def __init__(self, env: dict[str, str], reply_in_thread: bool) -> None:
        self.env = env
        self.reply_in_thread = reply_in_thread

    @staticmethod
    def _chunks(text: str, max_chars: int = MAX_LARK_TEXT) -> list[str]:
        if not text:
            return [""]
        chunks: list[str] = []
        remaining = text
        while len(remaining) > max_chars:
            split = remaining.rfind("\n", 0, max_chars)
            if split < max_chars // 2:
                split = max_chars
            chunks.append(remaining[:split])
            remaining = remaining[split:].lstrip("\n")
        chunks.append(remaining)
        return chunks

    def reply(self, message_id: str, text: str, *, key_seed: str) -> None:
        for index, chunk in enumerate(self._chunks(text)):
            digest = hashlib.sha1(f"{key_seed}:{index}".encode("utf-8")).hexdigest()[:24]
            cmd = [
                "lark-cli",
                "im",
                "+messages-reply",
                "--as",
                "bot",
                "--message-id",
                message_id,
                "--text",
                chunk,
                "--idempotency-key",
                f"lcx-{digest}",
            ]
            if self.reply_in_thread:
                cmd.append("--reply-in-thread")
            proc = run_capture(cmd, env=self.env, timeout=30)
            if proc.returncode != 0:
                raise RuntimeError(
                    "lark reply failed: "
                    + (proc.stderr.strip() or proc.stdout.strip() or f"exit {proc.returncode}")
                )


class CodexRunner:
    def __init__(
        self,
        *,
        env: dict[str, str],
        workdir: str,
        sandbox: str,
        approve_for_me: bool,
        model: str | None,
        timeout: int,
        extra_args: list[str],
    ) -> None:
        self.env = env
        self.workdir = workdir
        self.sandbox = sandbox
        self.approve_for_me = approve_for_me
        self.model = model
        self.timeout = timeout
        self.extra_args = extra_args

    def run(
        self,
        prompt: str,
        event: dict[str, Any],
        *,
        thread_id: str | None,
    ) -> tuple[str, str | None]:
        with tempfile.TemporaryDirectory(prefix="lark-codex-") as tmpdir:
            final_path = Path(tmpdir) / "final.txt"
            if thread_id:
                cmd = [
                    "codex",
                    "exec",
                    "resume",
                    "--json",
                    "--output-last-message",
                    str(final_path),
                ]
                if self.model:
                    cmd.extend(["--model", self.model])
                cmd.extend(self.extra_args)
                cmd.extend([thread_id, "-"])
            else:
                cmd = [
                    "codex",
                    "exec",
                    "-C",
                    self.workdir,
                    "--json",
                    "--output-last-message",
                    str(final_path),
                ]
                if self.approve_for_me:
                    cmd.append("--approve-for-me")
                else:
                    cmd.extend(["--sandbox", self.sandbox])
                if self.model:
                    cmd.extend(["--model", self.model])
                cmd.extend(self.extra_args)
                cmd.append("-")

            wrapped_prompt = self._wrap_prompt(prompt, event)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=self.env,
                cwd=self.workdir,
                text=True,
                start_new_session=True,
            )
            try:
                stdout, stderr = proc.communicate(wrapped_prompt, timeout=self.timeout)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)
                except Exception:
                    proc.terminate()
                try:
                    proc.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except Exception:
                        proc.kill()
                return f"Codex timed out after {self.timeout}s.", thread_id

            observed_thread_id, last_agent_message = self._parse_json_events(
                stdout,
                fallback_thread_id=thread_id,
            )
            final = ""
            if final_path.exists():
                final = final_path.read_text(encoding="utf-8", errors="replace").strip()
            if not final:
                final = (last_agent_message or stderr.strip()).strip()
            if proc.returncode != 0:
                detail = stderr.strip() or stdout.strip() or f"exit {proc.returncode}"
                return f"Codex failed.\n\n{detail[-3000:]}", observed_thread_id
            return final or "Codex finished without a final message.", observed_thread_id

    @staticmethod
    def _parse_json_events(
        stdout: str,
        *,
        fallback_thread_id: str | None,
    ) -> tuple[str | None, str]:
        thread_id = fallback_thread_id
        last_agent_message = ""
        for line in stdout.splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if event.get("type") == "thread.started" and event.get("thread_id"):
                thread_id = str(event["thread_id"])
            item = event.get("item")
            if (
                event.get("type") == "item.completed"
                and isinstance(item, dict)
                and item.get("type") == "agent_message"
            ):
                last_agent_message = str(item.get("text") or "")
        return thread_id, last_agent_message

    def _wrap_prompt(self, prompt: str, event: dict[str, Any]) -> str:
        return (
            "You are being invoked by a local Lark-to-Codex bridge. "
            "The requester is remote, so do not ask for terminal approval. "
            "If a risky or destructive operation is needed, explain what you would do and stop. "
            "Keep the final response concise and include concrete file paths or commands when relevant.\n\n"
            f"Workspace: {self.workdir}\n"
            f"Lark chat_id: {event.get('chat_id')}\n"
            f"Lark message_id: {event.get('message_id')}\n\n"
            "Remote user request:\n"
            f"{prompt}\n"
        )


class Bridge:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.env = build_env()
        allowed = set(args.allowed_sender or [])
        if not args.allow_any_sender and not allowed:
            open_id = current_user_open_id(self.env)
            if open_id:
                allowed.add(open_id)
        self.allowed_senders = allowed
        self.allowed_chats = set(args.chat_id or [])
        self.state = State(args.state_file)
        self.lark = LarkClient(self.env, reply_in_thread=args.reply_in_thread)
        self.codex = CodexRunner(
            env=self.env,
            workdir=args.workdir,
            sandbox=args.codex_sandbox,
            approve_for_me=not args.no_codex_approve_for_me,
            model=args.codex_model,
            timeout=args.codex_timeout,
            extra_args=args.codex_arg or [],
        )
        self.jobs: queue.Queue[dict[str, Any]] = queue.Queue()
        self.busy = threading.Event()

    def run(self) -> None:
        if not self.allowed_senders and not self.args.allow_any_sender:
            raise RuntimeError("no allowed sender configured and current user open_id could not be detected")
        log(
            "bridge starting: "
            f"workdir={self.args.workdir} prefix={self.args.prefix!r} "
            f"sandbox={self.args.codex_sandbox} allowed_senders={sorted(self.allowed_senders)}"
        )
        threading.Thread(target=self._worker, daemon=True).start()
        while True:
            try:
                self._consume_once()
            except KeyboardInterrupt:
                raise
            except Exception as exc:
                log(f"consumer failed: {exc}; restarting in 5s")
                time.sleep(5)

    def _consume_once(self) -> None:
        cmd = ["lark-cli", "event", "consume", "im.message.receive_v1", "--as", "bot"]
        proc = subprocess.Popen(
            cmd,
            env=self.env,
            cwd=self.args.workdir,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = threading.Event()

        def read_stderr() -> None:
            assert proc.stderr is not None
            for line in proc.stderr:
                line = line.rstrip()
                if line:
                    log(f"event stderr: {line}")
                if "[event] ready event_key=im.message.receive_v1" in line:
                    ready.set()

        threading.Thread(target=read_stderr, daemon=True).start()
        if not ready.wait(timeout=45):
            proc.terminate()
            raise RuntimeError("event consumer did not become ready")

        assert proc.stdout is not None
        for line in proc.stdout:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                log(f"bad event json: {line[:500]}")
                continue
            self._handle_event(event)

        code = proc.wait(timeout=5)
        raise RuntimeError(f"event consumer exited with code {code}")

    def _handle_event(self, event: dict[str, Any]) -> None:
        message_id = str(event.get("message_id") or event.get("id") or "")
        sender_id = str(event.get("sender_id") or "")
        sender_type = str(event.get("sender_type") or "")
        chat_id = str(event.get("chat_id") or "")
        chat_type = str(event.get("chat_type") or "")
        message_type = str(event.get("message_type") or "")
        content = str(event.get("content") or "").strip()

        if not message_id or self.state.contains(message_id):
            return
        if sender_type == "bot":
            self.state.add(message_id)
            return
        if not self.args.allow_any_sender and sender_id not in self.allowed_senders:
            log(f"ignored sender={sender_id} message_id={message_id}")
            return
        if self.allowed_chats and chat_id not in self.allowed_chats:
            log(f"ignored chat={chat_id} message_id={message_id}")
            return
        if chat_type == "group" and not self.args.allow_group:
            return
        if message_type and message_type != "text":
            self._safe_reply(message_id, "Only text messages are supported.", key_seed=message_id)
            self.state.add(message_id)
            return

        prompt = self._extract_prompt(content)
        if prompt is None:
            return
        self.state.add(message_id)
        self.jobs.put({**event, "prompt": prompt})

    def _extract_prompt(self, content: str) -> str | None:
        text = content.strip()
        prefix = self.args.prefix
        if prefix:
            if text in {"/new", "new"}:
                return "__codex_new__"
            if not text.startswith(prefix):
                return None
            text = text[len(prefix) :].strip()
        if text in {"help", "-h", "--help"}:
            return "__bridge_help__"
        if text == "status":
            return "__bridge_status__"
        if text in {"/new", "new"}:
            return "__codex_new__"
        return text or "__bridge_help__"

    def _worker(self) -> None:
        while True:
            event = self.jobs.get()
            message_id = str(event.get("message_id") or event.get("id"))
            prompt = str(event["prompt"])
            self.busy.set()
            try:
                if prompt == "__bridge_help__":
                    result = self._help_text()
                elif prompt == "__bridge_status__":
                    result = self._status_text()
                elif prompt == "__codex_new__":
                    self.state.set_meta("codex_thread_id", None)
                    result = "Started a new Codex conversation. Send the next /codex message to create it."
                else:
                    thread_id = self.state.get_meta("codex_thread_id")
                    mode = "resume" if thread_id else "new"
                    log(f"running codex mode={mode} thread_id={thread_id} message_id={message_id}")
                    result, new_thread_id = self.codex.run(
                        prompt,
                        event,
                        thread_id=thread_id,
                    )
                    if new_thread_id:
                        self.state.set_meta("codex_thread_id", new_thread_id)
                self._safe_reply(message_id, result, key_seed=f"{message_id}:done")
            finally:
                self.busy.clear()
                self.jobs.task_done()

    def _safe_reply(self, message_id: str, text: str, *, key_seed: str) -> None:
        try:
            self.lark.reply(message_id, text, key_seed=key_seed)
        except Exception as exc:
            log(f"reply failed for {message_id}: {exc}")

    def _help_text(self) -> str:
        return (
            "Lark Codex bridge is online.\n\n"
            f"Use: {self.args.prefix} <request>\n"
            "New conversation: /new\n"
            f"Status: {self.args.prefix} status\n\n"
            "Requests are executed sequentially. By default each request resumes the same Codex thread."
        )

    def _status_text(self) -> str:
        return (
            "Bridge status:\n"
            f"- workdir: {self.args.workdir}\n"
            f"- sandbox: {self.args.codex_sandbox}\n"
            f"- busy: {self.busy.is_set()}\n"
            f"- queued: {self.jobs.qsize()}\n"
            f"- codex_thread_id: {self.state.get_meta('codex_thread_id') or 'NEW'}\n"
            f"- allowed_senders: {', '.join(sorted(self.allowed_senders)) or 'ANY'}"
        )


def self_check(args: argparse.Namespace) -> int:
    env = build_env()
    checks = [
        ["lark-cli", "--version"],
        ["lark-cli", "auth", "status", "--json", "--verify"],
        ["lark-cli", "event", "schema", "im.message.receive_v1", "--json"],
        ["codex", "exec", "--version"],
    ]
    ok = True
    for cmd in checks:
        proc = run_capture(cmd, env=env, timeout=30)
        name = " ".join(cmd)
        if proc.returncode == 0:
            output = (proc.stdout or proc.stderr).strip().splitlines()
            log(f"OK: {name}: {output[0] if output else ''}")
        else:
            ok = False
            log(f"FAIL: {name}: {(proc.stderr or proc.stdout).strip()}")
    if args.check_event:
        proc = run_capture(
            [
                "lark-cli",
                "event",
                "consume",
                "im.message.receive_v1",
                "--as",
                "bot",
                "--timeout",
                "3s",
            ],
            env=env,
            timeout=10,
        )
        text = (proc.stderr + proc.stdout).strip()
        if proc.returncode == 0 and "ready event_key=im.message.receive_v1" in text:
            log("OK: event consume im.message.receive_v1 became ready")
        else:
            ok = False
            log(f"FAIL: event consume readiness: {text}")
    return 0 if ok else 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a Lark IM to Codex CLI bridge.")
    parser.add_argument("--workdir", default=DEFAULT_WORKDIR)
    parser.add_argument("--prefix", default="/codex")
    parser.add_argument("--allowed-sender", action="append", default=[])
    parser.add_argument("--allow-any-sender", action="store_true")
    parser.add_argument("--chat-id", action="append", default=[])
    parser.add_argument("--allow-group", action="store_true")
    parser.add_argument("--state-file", default=DEFAULT_STATE)
    parser.add_argument("--reply-in-thread", action="store_true")
    parser.add_argument("--codex-sandbox", default="workspace-write", choices=["read-only", "workspace-write", "danger-full-access"])
    parser.add_argument("--no-codex-approve-for-me", action="store_true")
    parser.add_argument("--codex-model", default=None)
    parser.add_argument("--codex-timeout", type=int, default=1800)
    parser.add_argument("--codex-arg", action="append", default=[])
    parser.add_argument("--self-check", action="store_true")
    parser.add_argument("--check-event", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    Path(DEFAULT_LOG_DIR).mkdir(parents=True, exist_ok=True)
    if args.self_check:
        return self_check(args)
    Bridge(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
