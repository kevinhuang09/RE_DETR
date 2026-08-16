#!/bin/bash

# 1. 建立資料夾結構 (注意：test 資料夾僅建立 images，不建立 labels)
mkdir -p dataset/train/images
mkdir -p dataset/train/labels
mkdir -p dataset/val/images
mkdir -p dataset/val/labels
mkdir -p dataset/test/images

# 2. 自動生成修正後的 data.yaml (已移除 test 路徑)
cat << 'EOF' > dataset/data.yaml
path: ./dataset
train: train/images
val: val/images

names:
  0: plastic_bottle
  1: syringe
  2: straw
EOF

# 3. 自動生成訓練腳本 train.py
cat << 'EOF' > train.py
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
EOF

# 4. 自動生成無標籤 test 測試預測腳本 predict.py
cat << 'EOF' > predict.py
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
EOF

echo "✅ 架構與檔案生成完畢！"