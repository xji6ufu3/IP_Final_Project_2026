# 2026 影像處理期末專案 — Task 1
## Wrist X-ray Bone Segmentation

本文件說明 **Task 1：三塊腕骨分割** 的作業要求、資料集、評估方式與範例 GUI 使用方法。

### 一、作業目標

請使用傳統影像處理與基礎演算法，針對每張手腕 X-ray 自動分割：

- **Capitate（頭狀骨）**
- **Scaphoid（舟狀骨）**
- **Lunate（月狀骨）**

每塊骨頭分別輸出一張 Binary Mask，並計算 Dice Coefficient。X-ray 為二維投影，三塊骨頭的標註區域可能重疊；不要求三張 Mask 互斥。

### 二、資料集

本作業公開 20 張右手 X-ray，影像大小 **650 × 650**，檔名為 `0.bmp` 到 `19.bmp`，並提供各骨頭的分割 Ground Truth：

```text
Public_20/
├── images/          # 0.bmp ~ 19.bmp
└── GT/
    ├── Capitate/    # 0.npy ~ 19.npy
    ├── Scaphoid/    # 0.npy ~ 19.npy
    └── Lunate/      # 0.npy ~ 19.npy
```

GT 僅供觀察與 Dice 評估；**不得將 GT 作為預測演算法輸入、直接回傳 GT，或根據檔名硬編碼預測結果。**

### 三、評估指標（Dice Coefficient）

本作業以 **Dice Coefficient（Dice 相似度係數）** 評估分割結果與 Ground Truth 的重疊程度：

$$
\mathrm{Dice}(A,B)=\frac{2|A\cap B|}{|A|+|B|}
$$

其中：

- $A$：學生預測的 Binary Mask。
- $B$：對應骨頭的 Ground Truth Mask。
- $|A\cap B|$：預測與 GT 重疊的像素數量。
- $|A|$、$|B|$：各 Mask 的前景像素數量。

Dice 的數值介於 **0 到 1**；越接近 **1** 代表重疊程度越高，**1** 表示兩者完全一致，**0** 表示完全沒有重疊。**Capitate、Scaphoid、Lunate** 三塊骨頭須分別計算 Dice。

### 四、範例 GUI（選用）

本次提供 **Wrist X-ray Analysis Viewer — Task 1**，可載入 X-ray、GT 與學生預測 Mask，顯示三骨輪廓、各骨頭 Dice，並匯出 Dice CSV。GUI **只讀取已輸出的結果，不會替學生執行演算法**。

學生也可以自行設計介面；只要能展示原始影像、三骨預測分割與各自的 Dice 即可。

**僅使用本 GUI 時**，需要依照下方格式準備預測檔案：

```text
Student_Output/
├── Capitate/        # 0.npy ~ 19.npy
├── Scaphoid/        # 0.npy ~ 19.npy
└── Lunate/          # 0.npy ~ 19.npy
```

每張 `.npy` 為 `(650, 650)` 二維 Binary Mask，內容為 0/1（GUI 也接受 0/255），座標必須對應原始 X-ray。

### 五、執行 GUI

建議使用 Python 3.10–3.12。若系統已安裝 Tkinter，於 `main.py` 所在目錄執行：

```bash
python -m pip install -r requirements.txt
python main.py
```

GUI 中，X-ray 選擇 `Public_20/images`，GT 選擇 `Public_20/GT`，學生預測結果選擇 `Student_Output`。尚無預測時可不選，Dice 顯示 N/A 為正常狀況。

### 六、報告與 Demo 原則

請說明分割方法、主要參數、影像處理流程，展示原圖、主要處理過程、三塊骨頭的最終預測與 Dice。Demo 時須**實際執行演算法**處理所提供的測試影像。

繳交時應提供原始碼；可將程式打包為可執行檔，或提供文字檔說明執行入口、環境與指令，以便助教重現執行結果。詳細時程依課程公告。

