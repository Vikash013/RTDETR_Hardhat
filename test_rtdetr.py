import os
from ultralytics import RTDETR

if __name__ == "__main__":
    # Load the trained RTDETR weights from the train-6 run
    model = RTDETR("runs/detect/train-6/weights/best.pt")

    # stream=True keeps RAM usage low across the test folder
    # conf=0.4 sets the confidence threshold for predictions to 40%
    results = model.predict(
        source="coco_dataset/images/test",
        save=True,
        conf=0.4,
        stream=True
    )

    for r in results:
        c = r.boxes.cls.tolist()
        no_hardhat = c.count(0)  # head
        hardhat = c.count(1)     # helmet
        total = no_hardhat + hardhat

        print(f"{os.path.basename(r.path)} -> Total Persons: {total} | Wearing Hard Hat: {hardhat} | Not Wearing Hard Hat: {no_hardhat}")
