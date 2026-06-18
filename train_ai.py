import os
import cv2
import numpy as np
import torch
from ultralytics import YOLO

# ─── 🌟 核心：自動幾何校準數據集生成器 ───
def generate_auto_calibration_dataset():
    base_dir = "./auto_calib_dataset"
    print("🔄 [1/3] 正在原地生成 300 張全自動幾何校準演練圖...")
    
    for s in ["train", "val"]:
        os.makedirs(f"{base_dir}/{s}/images", exist_ok=True)
        os.makedirs(f"{base_dir}/{s}/labels", exist_ok=True)

    # 訓練集生成 250 張，驗證集 50 張
    for mode in ["train", "val"]:
        count = 250 if mode == "train" else 50
        for img_idx in range(count):
            
            # 隨機模擬比賽現場的背景亮度 (20 ~ 60)
            bg_color = np.random.randint(20, 60)
            img = np.ones((480, 640, 3), dtype=np.uint8) * bg_color
            
            label_lines = []
            
            # 隨機產生整張九宮格在畫面中的透視與縮放比例 (模擬相機拿遠拿近)
            scale_x = np.random.uniform(0.85, 1.15)
            scale_y = np.random.uniform(0.85, 1.15)
            shift_x = np.random.randint(-30, 30)
            shift_y = np.random.randint(-30, 30)

            # 動態繪製 3x3 陣列
            for row in range(3):
                for col in range(3):
                    # 透過數學公式，讓 9 個圓孔的座標產生「隨機動態形變」與「位置跳動」
                    cx = int((160 + col * 160) * scale_x + shift_x)
                    cy = int((120 + row * 120) * scale_y + shift_y)
                    r = int(np.random.randint(28, 42) * ((scale_x + scale_y) / 2))
                    
                    # 邊界防呆
                    cx = max(r + 5, min(640 - r - 5, cx))
                    cy = max(r + 5, min(480 - r - 5, cy))

                    # 隨機模擬現場光源（有的孔發亮、有的孔因為陰影變暗）
                    hole_color = np.random.randint(200, 255)
                    cv2.circle(img, (cx, cy), r, (hole_color, hole_color, hole_color), -1)
                    
                    # 隨機加一點邊緣反光
                    if np.random.rand() > 0.5:
                        cv2.circle(img, (cx, cy), r + np.random.randint(1, 4), (120, 120, 120), 1)

                    # 自動換算並輸出給 AI 的幾何校準答案 (YOLO 標準化格式)
                    x_center = cx / 640.0
                    y_center = cy / 480.0
                    w_norm = (r * 2) / 640.0
                    h_norm = (r * 2) / 480.0
                    label_lines.append(f"0 {x_center:.6f} {y_center:.6f} {w_norm:.6f} {h_norm:.6f}\n")
            
            # 保存影像與答案標記文字
            cv2.imwrite(f"{base_dir}/{mode}/images/calib_{img_idx}.jpg", img)
            with open(f"{base_dir}/{mode}/labels/calib_{img_idx}.txt", "w") as f:
                f.writelines(label_lines)

    # 建立配置 YAML
    yaml_content = f"""path: {os.path.abspath(base_dir)}
train: train/images
val: val/images
names:
  0: hole
"""
    with open(f"{base_dir}/data.yaml", "w", encoding="utf-8") as f:
        f.write(yaml_content)
    print(f"✅ 幾何校準數據集部署完畢！")

def main():
    # 執行數據集工廠
    generate_auto_calibration_dataset()

    # ─── 2. 硬體檢查 ───
    chosen_device = 0 if torch.cuda.is_available() else 'cpu'
    print(f"\n🔄 [2/3] 硬體加速確認: 使用 {str(chosen_device).upper()} (RTX 3060)")

    # ─── 3. 注入模型開練 ───
    print("\n🔄 [3/3] 載入 YOLOv8 核心，開啟 300 張動態幾何圖集交叉演練...")
    model = YOLO('yolov8n.pt')

    model.train(
        data="./auto_calib_dataset/data.yaml",
        epochs=40,               # 40 輪交叉驗證，足以讓 AI 學會自動校準
        imgsz=640,
        device=chosen_device,
        
        # 🌟 啟動極限空間泛化：強迫 AI 在大腦中自己做幾何空間校正
        degrees=20.0,            # 隨機旋轉 20 度（模擬雲台斜看）
        scale=0.6,               # 隨機縮放（模擬相機遠近距離）
        translate=0.2,           # 隨機平移
        shear=10.0,              # 隨機透視剪切（防斜拍變形大招）
        perspective=0.001,       # 開啟 3D 透視變換特徵
        mosaic=0.0,              
        optimizer='AdamW',
        lr0=0.001,
        cos_lr=True,
        project='Taiko_Shohei',
        name='Grid_Hole_Pro'
    )

    print("\n🎉 【大功告成】具備自動校準能力的專屬大腦訓練完畢！")
    print("👉 請將 ./Taiko_Shohei/Grid_Hole_Pro/weights/best.pt 移至根目錄下執行測試！")

if __name__ == "__main__":
    main()