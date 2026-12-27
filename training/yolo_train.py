import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO


def oversampling(root, weights):
    samples = []

    for img in (root / "train/images").glob("*"):
        if img.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
            continue

        label = root / "train/labels" / f"{img.stem}.txt"

        lines = label.read_text().splitlines() if label.exists() else []
        classes = {int(x.split()[0]) for x in lines if x.strip()}

        repeat = max((weights.get(c, 1) for c in classes), default=1)
        samples.extend([str(img)] * repeat)

    if not samples:
        raise ValueError("Không tìm thấy ảnh train")

    (root / "train_oversampled.txt").write_text("\n".join(samples))

    print(f"Original: {len(set(samples))} images")
    print(f"Oversampled: {len(samples)} images")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data_path", type=str)
    args = parser.parse_args()

    dataset_path = Path(args.data_path).resolve()
    root = dataset_path / "RDD_SPLIT"
    yaml_path = dataset_path / "data_oversampled.yaml"

    # Class oversampling
    weights = {
        0: 1,  # Longitudinal crack
        1: 2,  # Transverse crack
        2: 2,  # Alligator crack
        3: 2,  # Other corruption
        4: 3,  # Pothole
    }

    oversampling(root, weights)

    data_config = {
        "path": str(root),
        "train": "train_oversampled.txt",
        "val": "val/images",
        "test": "test/images",
        "nc": 5,
        "names": {
            0: "longitudinal crack",
            1: "transverse crack",
            2: "alligator crack",
            3: "other corruption",
            4: "Pothole",
        },
    }

    with open(yaml_path, "w") as f:
        yaml.safe_dump(data_config, f, sort_keys=False)

    model = YOLO("yolo26m.pt")

    model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=800,
        batch=16,
        patience=15,
        device="0",

        # Augmentation
        degrees=5,
        translate=0.1,
        scale=0.3,
        fliplr=0.5,
        flipud=0.0,
        mosaic=0.5,
        mixup=0.0,
        hsv_h=0.015,
        hsv_s=0.4,
        hsv_v=0.4,
        close_mosaic=10,

        project="runs/train",
        name="roadedge-yolo26m-aug",
        exist_ok=True
    )