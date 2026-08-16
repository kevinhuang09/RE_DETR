from ultralytics import RTDETR

if __name__ == '__main__':
    # 載入訓練好的權重
    model = RTDETR("runs/detect/train/weights/best.pt")

    # 針對沒有 label 的 test 照片進行推論
    results = model.predict(
        source="dataset/test/images",
        conf=0.25,
        save=True,
        save_txt=True,
        device=0
    )
    print("✅ 預測完成！照片與 txt 結果已儲存至 runs/detect/predict/")
