from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def test_bundle_code_contract_passes():
    from scripts.verify_bundle import verify_code

    checks, configs = verify_code()
    assert checks and all(check.passed for check in checks), [
        check for check in checks if not check.passed
    ]
    assert configs["qwen_rded_mosaic_ipc40.yaml"]["ipc"] == 40


def test_bundle_contains_no_runtime_artifacts_or_links():
    forbidden_names = {"artifact.pt", "meta.json", "history.json", "diagnostics.json"}
    for path in ROOT.rglob("*"):
        if any(part in {".venv", ".venv-qwen", "__pycache__", ".pytest_cache"} for part in path.parts):
            continue
        assert not path.is_symlink(), f"bundle must not depend on symlink: {path}"
        relative = path.relative_to(ROOT)
        if path.is_file():
            assert path.name not in forbidden_names, relative


def test_bundle_has_no_embedded_credentials():
    text_suffixes = {".py", ".sh", ".yaml", ".yml", ".md", ".txt", ".json"}
    credential_patterns = (
        re.compile(r"ssh\s+-p\s+\d+\s+[^\s]+@(?:\d{1,3}\.){3}\d{1,3}"),
        re.compile(
            r"(?:password|passwd|CADM_SSH_PASS)\s*[:=]\s*(['\"])(?!\$)[^'\"]{8,}\1",
            re.I,
        ),
        re.compile(
            r"^\s*(?:export\s+)?CADM_SSH_PASS\s*=\s*(?!['\"]?\$)[A-Za-z0-9_-]{8,}\s*$",
            re.I | re.M,
        ),
    )
    for path in ROOT.rglob("*"):
        if path.is_file() and path.suffix.lower() in text_suffixes:
            text = path.read_text(encoding="utf-8", errors="ignore")
            for pattern in credential_patterns:
                assert not pattern.search(text), f"credential-like text in {path}"
