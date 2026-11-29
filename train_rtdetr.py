from ultralytics import RTDETR

if __name__ == "__main__":  
    model = RTDETR("rtdetr-l.pt") # loading the pre-trained RTDETR model

    # Resolution of the dataset images are 320; patience=3 stops early if val mAP doesn't improve for 4 epochs
    # fraction=0.15 uses approx. 500 images, batch=4 processes 4 images per step to keep CPU RAM low and amp=False keeps Windows CPU stable
    # freeze=20 freezes the first 20 layers of the model to speed up training and prevent overfitting
    model.train(
        data="data.yaml",
        epochs=5,
        imgsz=320,
        fraction=0.15,
        batch=4,
        freeze=20,
        amp=False
    )

    # validate and print the mAP score 
    metrics = model.val()
    print(f"mAP50: {metrics.box.map50:.4f} | mAP50-95: {metrics.box.map:.4f}")
