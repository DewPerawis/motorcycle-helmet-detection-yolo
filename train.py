from ultralytics import YOLO
from multiprocessing import freeze_support

def main():
    model = YOLO("yolov8n.pt")

    model.train(
        data="data.yaml",
        epochs=50,
        imgsz=640,
        batch=8,
        workers=0,   
        name="helmet_detection"
    )

if __name__ == "__main__":
    freeze_support()
    main()
