import cv2
import os
import numpy as np
from ultralytics import YOLO

# ==================== 【 本機測試參數設定 】 ====================
MODEL_PATH = "best.pt"      # 確保 best.pt 放在同目錄下
TEST_IMAGE = "test.jpg"     # 比賽現場測試照片
# ================================================================

def main():
    print("=====================================================================")
    print(" 🎯 Taiko RoboCon - 12孔感知解算與文字特徵防呆過濾工具 ")
    print("=====================================================================")

    # 1. 載入模型大腦
    if not os.path.exists(MODEL_PATH):
        print(f"⚠️ [提示] 找不到專屬 '{MODEL_PATH}'，自動切換為官方 'yolov8n.pt' 測試。")
        model_path_actual = "yolov8n.pt"
    else:
        print(f"🔥 [INFO] 成功載入專屬視覺核心: {MODEL_PATH}")
        model_path_actual = MODEL_PATH

    model = YOLO(model_path_actual)

    if not os.path.exists(TEST_IMAGE):
        print(f"❌ 錯誤：找不到測試圖片 '{TEST_IMAGE}'！")
        return

    frame = cv2.imread(TEST_IMAGE)
    display_frame = frame.copy()

    # 2. YOLO AI 特徵提取 (conf 設 0.3 確保上方三個小深色洞也能抓到)
    results = model(frame, conf=0.3, verbose=False)
    detected_targets = []

    for result in results:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            x1, y1, x2, y2 = int(x1), int(y1), int(x2), int(y2)
            
            # 計算該框的幾何幾何維度
            box_w = x2 - x1
            box_h = y2 - y1
            aspect_ratio = box_w / float(box_h) if box_h > 0 else 0
            box_area = box_w * box_h
            
            # 🌟【終極防呆第一線】過濾掉英文字母與數字標籤
            # 1. 面積防呆：10 和 TEL 的字體框非常小，有效孔洞的面積一定大於這個雜訊門檻
            if box_area < 80: 
                continue
            # 2. 比例防呆：「1」字框極度細長 (aspect_ratio 很小)，孔洞是接近 1:1 的圓形或橢圓
            if aspect_ratio < 0.25 or aspect_ratio > 4.0:
                continue

            # 計算中心像素點 (u, v)
            u = int((x1 + x2) / 2)
            v = int((y1 + y2) / 2)
            
            detected_targets.append({'box': (x1, y1, x2, y2), 'center': (u, v)})

    print(f"🤖 AI 經過濾文字雜訊後，捕捉到 {len(detected_targets)} 個有效實體孔洞特徵。")

    # 3. 🌟【3x4 幾何矩陣防呆排序演算法】🌟
    # 第一步：先依 Y 軸 (v 座標) 由上至下進行縱向總排序（將畫面分成四層）
    detected_targets.sort(key=lambda item: item['center'][1])
    
    # 防呆機制：如果背景還是有多抓雜訊，強制只留最像孔洞結構的 12 個實體
    if len(detected_targets) > 12:
        # 依據你的雜訊位置，如果是最上方邊界，取後 12 個
        detected_targets = detected_targets[-12:]

    # 第二步：每次抽取 3 個（代表同一橫排，共四排），再依 X 軸 (u 座標) 由左至右精細橫向排序
    sorted_grid = []
    for i in range(0, len(detected_targets), 3):
        row = detected_targets[i:i+3]
        row.sort(key=lambda item: item['center'][0])
        sorted_grid.extend(row)

    print("\n================== 🎯 幾何像素座標輸出成果 ==================")
    
    # 4. 繪製成果與終端機座標輸出
    for index, item in enumerate(sorted_grid):
        grid_num = index + 1
        x1, y1, x2, y2 = item['box']
        u, v = item['center']
        
        # 繪製綠色偵測框與中心點
        cv2.rectangle(display_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.circle(display_frame, (u, v), 4, (0, 0, 255), -1)
        
        text_num = f"No.{grid_num}"
        text_coord = f"({u},{v})"
        
        cv2.putText(display_frame, text_num, (x1, y1 - 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 255), 2)
        cv2.putText(display_frame, text_coord, (x1, y1 - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 128, 0), 2)
        
        print(f"孔洞編號【 No.{grid_num:2d} 】-> 中心像素座標: U = {u:3d}, V = {v:3d}")

    print("=============================================================")
    print("\n [INFO] 辨識與座標計算完成。請在彈出的畫面上按「任意鍵」結束程式...")

    cv2.imshow("Taiko RoboCon - 12-Hole Grid Test", display_frame)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()