import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('data_path', type=str, help='Path to the dataset directory')

    args = parser.parse_args()

    yaml_path = Path(args.data_path) / "data.yaml"
    if not yaml_path.exists():

        dataset_path = Path(args.data_path).resolve()

        data_config = {
            'path': str(dataset_path / "RDD_SPLIT"),
            'train': 'train/images',
            'val': 'valid/images',
            'test': 'test/images',
            'nc': 5,
            'names': {
                0: 'longitudinal crack',
                1: 'transverse crack',
                2: 'alligator crack',
                3: 'other corruption',
                4: 'Pothole'
            }
        }

        # Save the data.yaml file
        with open(dataset_path / "data.yaml", 'w') as f:
            yaml.dump(data_config, f, sort_keys=False, allow_unicode=True)

        print(f"data.yaml file created at {dataset_path / 'data.yaml'}")

    # Initialize the YOLO model

    model = YOLO("yolo26s.pt")  # Load a pretrained YOLO model

    # Train the model
    model.train(
        data=str(Path(args.data_path) / "data.yaml"),
        epochs=50,
        imgsz=640,
        batch=16,
        device='0',  # Use GPU if available
        project='runs/train',
        name='roadedge-yolo26s',
        exist_ok=True
    )

