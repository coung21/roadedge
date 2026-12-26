import yaml
import argparse
from pathlib import Path
from ultralytics import YOLO

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('data_path', type=str, help='Path to the dataset directory')

    args = parser.parse_args()

    dataset_path = Path(args.data_path).resolve()
    yaml_path = dataset_path / "data.yaml"
    
    if not yaml_path.exists():


        data_config = {
            'path': str(dataset_path / "RDD_SPLIT"),
            'train': 'train/images',
            'val': 'val/images',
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
        with open(yaml_path, 'w') as f:
            yaml.dump(data_config, f, sort_keys=False, allow_unicode=True)

        print(f"data.yaml file created at {yaml_path}")

    # Initialize the YOLO model

    model = YOLO("yolo26m.pt")  # Load a pretrained YOLO model

    # Train the model
    model.train(
        data=str(yaml_path),
        epochs=100,
        imgsz=800,
        batch=12,
        patience=15,
        device='0',  # Use GPU if available
        project='runs/train',
        name='roadedge-yolo26m',
        exist_ok=True
    )

