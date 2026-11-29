import cv2
from ultralytics import RTDETR

if __name__ == "__main__":
    # Load your trained RT-DETR weights
    model = RTDETR("runs/detect/train-6/weights/best.pt")

    # Use 0 for laptop webcam, or replace with a video path like "site_footage.mp4"
    SOURCE = 0

    results = model.predict(
        source=SOURCE,
        conf=0.45,
        imgsz=320,
        stream=True,
        verbose=False
    )

    for r in results:
        frame = r.plot()  # frame with bounding boxes drawn
        c = r.boxes.cls.tolist()

        no_hardhat = c.count(0)  # head
        hardhat = c.count(1)     # helmet
        total = no_hardhat + hardhat

        # Draw live summary banner on top-left of the video feed
        # Green banner: everyone detected in frame is wearing a hard hat (No Hard Hat: 0)
        # Red banner: at least one person without a hard hat is detected (No Hard Hat > 0)
        status_text = f"Total: {total} | Hard Hat: {hardhat} | No Hard Hat: {no_hardhat}"
        banner_color = (0, 0, 220) if no_hardhat > 0 else (0, 160, 0)

        cv2.rectangle(frame, (10, 10), (520, 50), banner_color, -1)
        cv2.putText(frame, status_text, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        cv2.imshow("RT-DETR Real-Time Hard Hat Monitor (Press Q to Quit)", frame)

        # Press 'q' to close the live window
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cv2.destroyAllWindows()
