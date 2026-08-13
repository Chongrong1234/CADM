from pathlib import Path

from dataset import load_dataset


def test_tiny_imagenet_uses_val_annotations(tmp_path):
    root = tmp_path / "tiny-imagenet-200"
    class_name = "n00000001"
    (root / "train" / class_name / "images").mkdir(parents=True)
    (root / "val" / "images").mkdir(parents=True)

    from PIL import Image

    Image.new("RGB", (64, 64)).save(root / "train" / class_name / "images" / "train.JPEG")
    Image.new("RGB", (64, 64)).save(root / "val" / "images" / "val.JPEG")
    (root / "val" / "val_annotations.txt").write_text(
        f"val.JPEG\t{class_name}\t0\t0\t64\t64\n", encoding="utf-8")

    channel, im_size, classes, names, mean, std, train, test = load_dataset(
        "TinyImageNet", str(tmp_path), fallback_to_synthetic=False)
    assert channel == 3
    assert im_size == (32, 32)
    assert classes == 200
    assert len(train) == 1
    assert len(test) == 1
    assert test.targets.tolist() == [0]
