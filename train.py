from ultralytics import RTDETR

if __name__ == '__main__':
    model = RTDETR("rtdetr-l.pt")
    results = model.train(
        data="dataset/data.yaml",
        epochs=100,
        imgsz=640,
        batch=8,
        device=0,
        optimizer="AdamW"
    )
