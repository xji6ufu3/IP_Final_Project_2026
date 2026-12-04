# 手腕 X-ray 三塊腕骨分割（Task 1）— 專案說明、背景知識與完整解法

> **v2 更新（最終版）**：新增 **方法 B「Atlas」**（`carpal_atlas.py`，`run_task1.py` 的預設方法）：
> 多尺度 NCC 模板比對 ＋ 部件投票（Pictorial Structures）定位 ＋ 本文件 §6 的 DP 主動輪廓與參考形狀先驗。
> Public_20 平均 Dice 由 **0.8815 → 0.9340**（leave-one-out 0.9288），15 號由 0.69 → 0.91、16 號由 0.76 → 0.89。
> 完整方法、參數與結果請見正式報告 **[docs/Task1_Report.md](docs/Task1_Report.md)**（PDF：`docs/Task1_Report.pdf`）。
> 本文件 §4–§6 詳述的是方法 A（`--method classic`），它仍是方法 B 的邊界求解核心；§0、§2、§3 已更新為最終版。

> 本文件依 `作業說明.pdf` 與課程簡報（`期末專案 - 手腕 X-ray 骨骼分割與關節間隙寬度量測.pptx`）撰寫。
> 內容包含：專案架構、各檔案用途、使用方法、題目背景知識、影像特徵分析（以 `Public_20/0.png` 與其 GT 驗證）、
> 依傳統影像處理教科書方法設計的完整演算法、參數、評估結果、GUI 截圖與失敗分析。

---

## 0. 一分鐘總結

| 項目 | 內容 |
|---|---|
| 任務 | 對每張 650×650 手腕 X-ray，分別輸出 **Capitate / Scaphoid / Lunate** 三張 Binary Mask（可互相重疊） |
| 最終方法（B，Atlas） | CLAHE → Gaussian → **多尺度 NCC 模板比對＋部件投票** 定位 → 極座標徑向邊緣 → **DP 最佳閉合輪廓（離散 snake）＋參考形狀先驗** → 與參考形狀融合 |
| 對照方法（A，Classic） | 同樣的 DP 輪廓，但用橢圓先驗與三骨群組邊緣搜尋定位（§6） |
| 是否使用 GT 推論 | **否**。推論只讀影像與固定的 `atlas/carpal_atlas.npz`；GT 只在 `evaluate.py`、`tools/make_figures.py` 用於算 Dice、畫比較圖 |
| Public_20 結果（B） | **Capitate 0.9339、Scaphoid 0.9231、Lunate 0.9450，平均 0.9340**；所有影像三骨平均 ≥ 0.88 |
| 泛化檢查（B） | leave-one-out（每張影像的 atlas 只用其餘 19 張製作）平均 **0.9288** |
| 方法 A | 平均 0.8815（leave-one-out 0.881） |
| 執行時間 | B 約 0.7 秒/張、A 約 1.5 秒/張（CPU） |
| GUI | 老師的 `main.py` 實際載入 `Student_Output`，三骨輪廓與 Dice 正常顯示（docs/figures/gui_*.png） |

## 1. 作業要求重點（取自 作業說明.pdf / 簡報）

1. 使用 **傳統影像處理與基礎演算法**（課程教過的方法）自動分割三塊腕骨。
2. 每塊骨頭各輸出一張 Binary Mask；X-ray 是 2D 投影，**三張 Mask 可以重疊，不要求互斥**。
3. 以 Dice 評估：`Dice(A,B) = 2|A∩B| / (|A|+|B|)`，三骨分別計算。
4. **禁止**：直接回傳 GT、以任何形式把 GT 當 `predict_mask` 輸入、只對 GT 做形態學當預測、硬編碼 GT 結果。
5. 若使用範例 GUI，預測需放在 `Student_Output/{Capitate,Scaphoid,Lunate}/<id>.npy`，`(650,650)`、值為 0/1。
6. 報告需說明演算法步驟、參數、Pipeline，並展示原圖、邊緣偵測、最終分割與三骨 Dice；Demo 當天會給 **額外測試資料**，需現場實際執行演算法。

> 備註：說明文件寫影像為 `0.bmp ~ 19.bmp`，但本 repo 中實際是 `0.png ~ 19.png`（其中 15.png 為灰階 L 模式，其餘為 RGB）。
> `core.get_images()` / `core.get_xray()` 已支援各種副檔名並統一轉成灰階，因此程式不受影響。

---

## 2. 專案架構與檔案說明

```text
IP_Final_Project_2026/
├── 作業說明.pdf / 期末專案 - ...pptx / README.md   # 老師提供的說明
├── requirements.txt             # numpy / Pillow / opencv-python
├── core.py / main.py            # 老師提供：I/O、Dice、GUI
├── Public_20/images, Public_20/GT
│
├── segmentation.py              # 方法 A（classic）＋ 共用的前處理、極座標邊緣、DP 主動輪廓
├── carpal_atlas.py              # 方法 B（atlas，預設）：NCC 模板比對、部件投票、參考形狀融合
├── atlas/carpal_atlas.npz       # 方法 B 的固定參考資料：4 張灰階模板、3 組位移、3 條參考形狀 r(θ)（不含 mask）
├── run_task1.py                 # 執行入口：--method atlas|classic，--steps 輸出處理過程圖
├── evaluate.py                  # Dice 評估（core.py 同一套公式）＋ CSV
├── tools/make_figures.py        # 報告圖（GT 只用於畫圖）
│
├── Student_Output/              # 方法 B 結果（GUI 讀這個）
├── Student_Output_Classic/      # 方法 A 結果
├── Student_Output_LOO/          # 方法 B 的 leave-one-out 結果（驗證用）
├── Process_Steps/               # 每張影像的處理過程圖 <id>_steps.png 與最終疊圖 <id>_final.png
├── task1_dice_scores*.csv       # 三種結果的 Dice（與 GUI 匯出格式相同）
├── docs/Task1_Report.md / .pdf  # ★ 正式中文報告
├── docs/figures/                # 報告圖與 GUI 截圖
└── PROJECT_GUIDE.md             # 本文件
```

### 2.1 老師提供的檔案

| 檔案 | 重點 |
|---|---|
| `core.py` | `BONES=('Capitate','Scaphoid','Lunate')`；`get_images()` 依數字排序讀資料夾；`get_xray()` 轉 8-bit 灰階；`get_mask()` 檢查 `.npy` 尺寸、型別、值必須屬於 {0,1,255}；`dice_score()`（兩者皆空時回傳 1）；`render_mask_view()` 綠色＝GT、紅色＝預測；`export_dice_csv()`；`inspect_all_paths()` 路徑診斷 |
| `main.py` | Tkinter GUI：選 X-ray / GT / 學生預測三個資料夾，左側原圖，右側三骨各一格顯示 GT（綠）與預測（紅）輪廓及 Dice；可「匯出 Dice CSV」、「檢查路徑」；若 GT 與預測選到同一資料夾會自動清空預測（防作弊）。支援命令列 `--xrays --gt --pred` |

### 2.2 本專案新增的檔案

| 檔案 | 主要函式 / 用途 |
|---|---|
| `carpal_atlas.py` | `AtlasParams`、`load_atlas()`、`locate()`（多尺度 NCC＋部件投票）、**`segment_wrist_atlas(gray, atlas)`（方法 B 推論入口）** |
| `segmentation.py` | `Params`（所有參數集中管理）、`preprocess()`、`PolarEdge`（極座標展開與徑向邊緣）、`prior_radius()`（橢圓先驗）、`contour_cost()`（能量）、`dp_closed_contour()`（批次 DP 最佳閉合路徑）、`global_search()`（三骨群組定位）、`segment_bone()`（單骨中心精修）、**`segment_wrist(gray)`（唯一推論入口）** |
| `run_task1.py` | 讀資料夾所有影像 → 方法 B（預設）或 A → 存成 `uint8` 0/1 `.npy`；`--steps` 另存每張的處理過程合成圖（原圖、CLAHE、Gaussian、Sobel、Canny、定位、極座標 DP、最終分割） |
| `evaluate.py` | 逐張逐骨 Dice、平均、最小/最大值，並呼叫 `core.export_dice_csv` 輸出 CSV |
| `tools/make_figures.py` | 產生 `docs/figures/fig1~fig4`（需要 matplotlib，僅用於報告） |

---

## 3. 使用說明

### 3.1 環境

- Python 3.10–3.12（老師建議；本專案在 3.12 與 3.13 皆測試過，兩者輸出的 mask 逐像素完全相同）
- `pip install -r requirements.txt`（numpy、Pillow、opencv-python）
- GUI 需要 Tkinter（Windows / macOS 的官方 Python 內建；Linux 需 `sudo apt install python3-tk`，若 `ImageTk` 匯入失敗再裝 `python3-pil.imagetk`）
- 只有產生報告圖時才需要 `matplotlib`

### 3.2 執行分割（產生 Student_Output）

```bash
python -m pip install -r requirements.txt
```

```bash
python run_task1.py
```

預設讀 `Public_20/images`，以方法 B 輸出到 `Student_Output/`。要用方法 A：`python run_task1.py --method classic --out Student_Output_Classic`。Demo 當天換成助教的測試資料夾：

```bash
python run_task1.py --images <Demo資料夾>/images --out Student_Output_Demo --steps Process_Steps_Demo
```

### 3.3 評估 Dice

```bash
python evaluate.py --gt Public_20/GT --pred Student_Output --csv task1_dice_scores.csv
```

### 3.4 用老師的 GUI 顯示

```bash
python main.py --xrays Public_20/images --gt Public_20/GT --pred Student_Output
```

或直接 `python main.py`，在介面中：X-ray 選 `Public_20/images`（會自動偵測 `Public_20/GT`）、學生預測結果選 `Student_Output`，即可切換影像、看三骨輪廓與 Dice、匯出 CSV。

### 3.5 產生報告用圖（選用）

```bash
python tools/make_figures.py
```

---

## 4. 背景知識

### 4.1 腕骨解剖

手腕有 8 塊腕骨，排成兩列：

- **近端列（靠前臂）**：Scaphoid（舟狀骨）、Lunate（月狀骨）、Triquetrum（三角骨）、Pisiform（豆狀骨）
- **遠端列（靠掌骨）**：Trapezium（大多角骨）、Trapezoid（小多角骨）、**Capitate（頭狀骨）**、Hamate（鉤骨）

三塊目標骨的特性：

| 骨頭 | 位置與形狀 | 影像上的難點 |
|---|---|---|
| **Capitate** | 最大的腕骨，位於腕部正中央、第三掌骨基部正下方；長軸大致沿手指方向，近端是圓形「頭」，與 Lunate 形成關節 | 遠端與第 3 掌骨、兩側與 Trapezoid/Hamate 緊鄰；左下與 Scaphoid、下方與 Lunate **投影重疊** |
| **Scaphoid** | 近端列靠拇指側（橈側），細長、斜向的「腰果形」，跨越近端與遠端列 | 斜躺、長短軸比大；與 Capitate、Trapezium/Trapezoid、橈骨關節面重疊；姿勢不同時外形變化最大 |
| **Lunate** | 近端列中央，半月形，坐在橈骨的月狀窩上、Capitate 頭部的正下方 | 上方與 Capitate 頭、內側與 Scaphoid、外側與 Triquetrum 重疊，下緣與橈骨關節面很接近 |

本資料集的方向（以 `0.png` 確認）：手指朝上、前臂朝下；**拇指在影像左側**，因此 Scaphoid 在左、Lunate 在中下、Capitate 在正中央，橈骨（Radius）在左下、尺骨（Ulna）在右下。

### 4.2 X-ray 成像原理與影像特徵

1. **衰減與亮度**：X-ray 穿過組織後強度依 Beer–Lambert 定律 `I = I₀·exp(-∫μ dl)` 衰減。骨骼（含鈣）衰減係數大 → 到達偵測器的劑量少 → 在一般顯示（骨白）下呈 **亮色**；軟組織較暗，空氣最暗。
2. **投影疊加**：X-ray 是 3D→2D 的投影，`∫μ dl` 沿射線累加，所以 **兩塊骨頭重疊的區域比單一骨頭更亮**。這正是 GT 三張 mask 會重疊的原因：每張 mask 是「該骨頭完整的投影輪廓」，不是互斥的分區。
3. **皮質骨 vs 海綿骨**：骨頭外圈是緻密的皮質骨（cortex），射線切線方向通過的路徑長，因此 **邊緣有一圈較亮的骨皮質線**；內部是海綿骨（trabecular bone），呈現細碎網狀紋理（高頻雜訊來源）。
4. **關節間隙**：相鄰腕骨之間有軟骨與關節腔，衰減低，在影像上是 **細的暗線**（joint space）。
5. **結論 → 骨頭邊界的影像特徵**：由骨頭內部往外走，到邊界時灰階會由 **亮 → 暗**（離開骨頭，進入關節間隙或軟組織，或從「重疊區」走到「只剩另一塊骨頭」）。這個「方向性的負向階躍」是本演算法最核心的特徵。

### 4.3 為什麼這題很難？

- 腕骨彼此擠在一起、互相重疊，三塊目標骨的平均灰階（約 187–200）與周圍骨骼/軟組織（約 176）差距很小 → **單純閾值（Otsu 等）無法把某一塊骨頭單獨切出來**。
- 海綿骨紋理會產生大量假邊緣（見 §6 圖 ⑤ 的 Canny 結果）。
- 重疊造成「骨頭內部也有強邊緣」（另一塊骨頭的邊）→ 輪廓容易縮到內側錯誤的邊上。
- 分水嶺（watershed）或區域成長等「分區式」方法得到的區域彼此互斥，但 GT 平均有 8–16% 的面積是重疊的（§5.2），先天就會損失 Dice。

---

## 5. 影像特徵分析與理論驗證（Public_20）

### 5.1 以 0.png 驗證

![0.png 與 GT、灰階剖面](docs/figures/fig1_gt_profile_img0.png)

- 左：原圖。中：GT 輪廓（紅 Capitate、綠 Scaphoid、藍 Lunate），三者確實互相重疊。
- 右：沿黃色虛線（x=333，穿過 Capitate 與 Lunate）的垂直灰階剖面：
  - 進入 Capitate（y≈248）時灰階明顯上升；Capitate 內部呈鋸齒狀波動（海綿骨紋理）。
  - **Capitate∩Lunate 的重疊帶（紫色區）灰階再上升一階**，符合「投影疊加更亮」。
  - 離開 Lunate 下緣（y≈457）後有一個陡降（進入橈腕關節間隙），然後在 y≈465 遇到橈骨又上升 —— 邊界就是「亮→暗」的負向階躍。

在全部 20 張影像上做定量驗證（只用於分析，不進入演算法）：

| 驗證項目 | 結果 |
|---|---|
| 每塊骨頭「邊界內側 3 px 平均灰階 − 邊界外側 3 px 平均灰階」> 0 | **60 / 60**（Capitate 平均 +8.6、Scaphoid +14.3、Lunate +11.8） |
| Capitate∩Lunate 重疊區比 Capitate 單獨區域更亮 | **20 / 20**（平均 201.6 vs 186.8） |
| Scaphoid∩Capitate 重疊區比 Scaphoid 單獨區域更亮 | **19 / 20**（平均 203.6 vs 195.8） |
| 三骨周邊 7 px 環帶平均灰階 | 175.9（只比骨頭本身低 10–25 個灰階 → 閾值法不可行） |

> 由此可知：**用「由內往外的方向性負梯度」找邊界是正確的物理特徵**；而 Capitate 的邊界對比最弱（+8.6），這也解釋了為什麼最後 Capitate 的 Dice 最低。

### 5.2 GT 的幾何統計（作為設計參數的參考）

| 骨頭 | 面積（px） | 中心平均 (x, y) ± 標準差 | 等效橢圓半軸 a / b、方向 | 與其他骨重疊比例 |
|---|---|---|---|---|
| Capitate | 10,381 – 18,445 | (328.6, 315.4) ± (10.1, 15.8) | 84.6 / 52.7，≈105° | 與 S 9.9%、與 L 9.3% |
| Scaphoid | 7,048 – 15,750 | (260.4, 378.4) ± (12.8, 17.0) | 70.9 / 48.6，≈42° | 與 C 13.0%、與 L 7.7% |
| Lunate | 5,302 – 12,421 | (350.4, 417.0) ± (14.4, 16.3) | 59.6 / 42.7，≈34° | 與 C 15.6%、與 S 10.2% |

觀察：

1. 影像已經裁切並大致對齊在手腕上，骨頭中心的變異只有約 ±10–17 px，但仍有離群（`16.png` 整體上移約 50 px、`15.png` 擺位與對比都不同）。
2. 大小變異約 ±15%（線性尺度），必須搜尋尺度。
3. 三骨的相對位置（Capitate 在上、Lunate 在其正下方、Scaphoid 在左下）非常穩定 → 可以把三骨當成一個「群組（constellation）」一起定位。
4. 形狀可用一個帶方向的橢圓粗略描述（Capitate 近乎直立、Scaphoid 與 Lunate 斜約 35–45°）。

> 這些數字只被用來 **設定少量的先驗參數**（每骨 2 個中心座標 + 3 個橢圓參數），相當於「醫學常識的量化」，不是把 GT mask 放進演算法。
> 為了確認沒有作弊式的過擬合，§7.2 做了 leave-one-out 檢查（受測影像的 GT 不參與中心先驗的計算），結果幾乎不變。

---

## 6. 方法：如何用教科書的傳統影像處理完成 Task 1

教科書對應以 Gonzalez & Woods《Digital Image Processing》（第 4 版）的章節主題為準（不同版本章節編號可能略有差異）：
強度轉換與空間濾波（直方圖等化、Gaussian 平滑、一階微分/Sobel）、幾何轉換與內插、影像分割（邊緣偵測、Canny）、
主動輪廓（snakes）、形態學（凸包、填洞）、以及以匹配（matching）做物件定位。

### 6.1 Pipeline 總覽

![處理流程](docs/figures/fig2_pipeline_img0.png)

```text
輸入灰階 X-ray (650×650)
  │ ① CLAHE                         —— 對比正規化（直方圖等化的局部版本）
  │ ② Gaussian 低通 σ=2             —— 抑制海綿骨紋理與雜訊
  │ ③ 以候選中心做極座標展開 P(θ,r)  —— 幾何轉換 + 雙線性內插，72 條射線 × 140 px
  │ ④ 徑向一階微分 e = max(0, −∂P/∂r) —— 只保留「亮→暗」的外側邊界
  │ ⑤ 能量 E(θ,r) = −e + 形狀先驗 − 外推偏好
  │ ⑥ 動態規劃求最小能量閉合路徑 r(θ) —— 離散主動輪廓（snake）
  │ ⑦ 三骨群組全域搜尋（平移 + 尺度）→ 每骨中心精修（重心迭代）
  │ ⑧ 多邊形填滿 → 凸包
  ▼
Capitate / Scaphoid / Lunate 三張 0/1 mask（可重疊）
```

### 6.2 各步驟詳解

**① CLAHE（Contrast Limited Adaptive Histogram Equalization）**
各張影像曝光差異大（`15.png` 整體平均只有 78，其他約 105–138）。CLAHE 在 8×8 個區塊內各自做直方圖等化並限制放大倍率（clip limit = 2），讓不同影像的骨頭邊界對比接近，同時不像全域等化那樣過度放大雜訊。

**② Gaussian 低通濾波（σ = 2 px）**
海綿骨紋理的週期大約只有數個像素，σ=2 的 Gaussian 可抑制它，但保留皮質骨邊界（寬度約 5–10 px）。σ 太小 → 假邊緣多；σ 太大 → 相鄰骨頭之間細的關節間隙被抹平（實測 σ=1.5 或 3 都較差）。

**③ 極座標展開（Polar transform）**
對一個候選中心 c=(cx,cy)，取 72 條射線（每 5°）、每條 0–139 px：
`P(θ_k, r) = S(cx + r·cosθ_k, cy + r·sinθ_k)`，用雙線性內插（`cv2.remap`）。
好處：在笛卡兒座標中「找一條包圍中心的閉合曲線」，變成在 P 上「每一列 θ 選一個 r」的問題，可以用 DP 精確求最佳解。

**④ 方向性邊緣偵測（徑向一階微分）**
`∂P/∂r ≈ [P(θ, r+2) − P(θ, r−2)] / 4`（中央差分，與 Sobel/Prewitt 同屬一階微分算子）。
依 §4.2/§5.1 的驗證，骨頭外邊界是「亮→暗」，所以只取 `e = max(0, −∂P/∂r) / 8`，並在 1.5 飽和（避免旁邊骨頭極強的皮質線主導）。
與 Canny（圖 ⑤）相比：Canny 不分方向、會把海綿骨紋理與其他骨頭的邊都抓進來；有方向性的徑向導數只回應「由中心看出去是外邊界」的邊，假邊少很多。

**⑤ 能量函數（主動輪廓的外部能量 + 形狀能量）**

```text
E(θ, r) = −e(θ, r)
          + w_prior · min( ((r − r_p(θ)) / (0.25·r_p(θ)))², 4 )   ← 形狀先驗
          − w_out · r / r_p(θ)                                     ← 偏好外側邊
r_p(θ) = a·b / sqrt( (b·cos(θ−φ))² + (a·sin(θ−φ))² )             ← 橢圓在角度 θ 的半徑
```

- 形狀先驗讓輪廓大致保持該骨頭的大小與傾斜方向，但允許 ±25% 的偏離（懲罰有上限 4，強邊緣仍可把輪廓拉走）。
- 外推偏好（w_out = 0.15）解決 §4.3 的「內側重疊邊」問題：同樣強度的兩條邊，選比較外面那條（骨頭的真正外輪廓）。

**⑥ 動態規劃求最佳閉合輪廓（離散 snake）**
限制相鄰射線的半徑變化 |r_k − r_{k−1}| ≤ 2 px（內部能量：連續、平滑），每變化 1 px 額外加 0.05。
遞迴式：`A_k(r) = E(θ_k, r) + min_{|d|≤2} [ A_{k−1}(r−d) + 0.05|d| ]`，回溯得 r(θ)。
為了讓輪廓「首尾相接」，把 72 個角度展開成 3 圈（216 步）做 DP，取中間那一圈 —— 此時路徑已與任意的起點無關，近似閉合。
這是 Amini 等人以 DP 解 snake 的經典作法，保證在離散空間取得 **全域最佳**，不會像梯度下降式 snake 卡在局部極小。
程式把多個候選中心一次批次計算（`dp_closed_contour` 的 N 維），所以全域搜尋也很快。

**⑦ 定位：三骨群組比對 + 中心精修**

1. **全域搜尋**：以三骨的標準中心（§5.2）為基準，把整個群組平移 dx∈[−48,48]、dy∈[−60,60]（步長 12）並縮放 s∈{0.9,1.0,1.1,1.2}，共 396 種候選；每種候選對三塊骨頭各跑一次 DP，
   分數 = 三骨輪廓平均邊緣能量總和 − 0.1·(dx²+dy²)/30² − 0.1·(ln s)²/0.01，取最高分。
   概念上就是 **模板/模型匹配（matching）**：找讓「三條合理骨頭輪廓同時落在強邊緣上」的位置與大小。用三骨一起比對比單骨穩定得多（單骨容易跑到相鄰的 Hamate、Trapezoid 上）。
2. **單骨精修**（3 次迭代）：在目前中心周圍 3×3（±8 px）找能量最好的極座標原點，再把原點移到所得區域的重心（質心），重新做 DP。極座標方法在中心接近骨頭重心時最準確。

**⑧ 後處理（形態學）**
`cv2.fillPoly` 填滿多邊形（等同填洞），再取 **凸包（convex hull）**。三塊腕骨在 X-ray 投影上幾乎都是凸形，凸包可修補 DP 在少數射線上被內側邊拉進去的小凹陷（實測讓平均 Dice 再提升約 0.001–0.002）。

### 6.3 參數表（`segmentation.Params`）

| 類別 | 參數 | 值 | 說明 |
|---|---|---|---|
| 前處理 | `clahe_clip`, `clahe_tiles` | 2.0, 8×8 | CLAHE |
| | `gauss_sigma` | 2.0 px | Gaussian 平滑 |
| 極座標 | `n_angles`, `max_radius` | 72（5°）、140 px | 射線數與長度 |
| 邊緣 | `deriv_step`, `edge_norm`, `edge_cap` | 2 px、8 灰階、1.5 | 中央差分半寬、正規化、飽和 |
| 能量 | `w_prior`, `prior_width`, `prior_cap` | 0.30、0.25、4 | 橢圓先驗 |
| | `w_outward` | 0.15 | 外側邊偏好 |
| | `max_step`, `w_smooth` | 2 px、0.05 | 輪廓平滑（內部能量） |
| 定位 | `search_dx`, `search_dy`, `search_scales` | ±48/12、±60/12、{0.9,1,1.1,1.2} | 全域群組搜尋 |
| | `shift_sigma`, `w_shift`, `w_scale` | 30 px、0.1、0.1 | 位移/尺度的軟限制 |
| | `refine_iters`, `refine_step`, `w_refine` | 3、8 px、0.05 | 單骨精修 |
| 先驗 | `centres` | C (328.6,315.4)、S (260.4,378.4)、L (350.4,417.0) | 標準中心 |
| | `ellipses` (a, b, φ) | C (78,50,105°)、S (66,46,42°)、L (56,41,34°) | 橢圓先驗（略小於 GT 等效橢圓，配合「外推偏好」） |

參數調整過程（在 Public_20 上，平均 Dice）：

| 改動 | 平均 Dice |
|---|---|
| 固定中心（不定位）+ DP、無形狀先驗 | 0.759 |
| + 橢圓形狀先驗 + 全域平移搜尋（無位移懲罰） | 0.798（2 張定位失敗） |
| + 位移軟限制 | 0.858 |
| + 尺度搜尋 + 批次精修 | 0.878 |
| + 外推偏好 w_out=0.15、CLAHE/σ/邊緣正規化微調 | 0.881 |
| + 凸包（最終版） | **0.8815** |
| 對照：已知正確中心（oracle）時 DP 單步上限（無先驗） | ≈ 0.83 |

（嘗試過但沒有幫助：σ=1.5/3、微分半寬 1/3/4、全域等化取代 CLAHE、單骨各自再搜尋尺度、更大的精修範圍、形態學開/閉運算。）

---

## 7. 結果（方法 A；最終版方法 B 的結果見 docs/Task1_Report.md §3）

### 7.1 Public_20 Dice（`python evaluate.py` 輸出）

| image | Capitate | Scaphoid | Lunate | Mean |
|---:|---:|---:|---:|---:|
| 0 | 0.8522 | 0.9645 | 0.8793 | 0.8987 |
| 1 | 0.8247 | 0.8686 | 0.9032 | 0.8655 |
| 2 | 0.7979 | 0.9592 | 0.8938 | 0.8837 |
| 3 | 0.9030 | 0.8530 | 0.9542 | 0.9034 |
| 4 | 0.9287 | 0.9624 | 0.8818 | 0.9243 |
| 5 | 0.9297 | 0.8976 | 0.9297 | 0.9190 |
| 6 | 0.9357 | 0.8406 | 0.9041 | 0.8934 |
| 7 | 0.8500 | 0.9447 | 0.9018 | 0.8988 |
| 8 | 0.8176 | 0.9265 | 0.9378 | 0.8940 |
| 9 | 0.9070 | 0.9031 | 0.8621 | 0.8907 |
| 10 | 0.8253 | 0.9442 | 0.9674 | 0.9123 |
| 11 | 0.8759 | 0.8595 | 0.9605 | 0.8986 |
| 12 | 0.9058 | 0.9065 | 0.7051 | 0.8391 |
| 13 | 0.9081 | 0.9360 | 0.9051 | 0.9164 |
| 14 | 0.9209 | 0.9403 | 0.8461 | 0.9025 |
| 15 | 0.7518 | 0.5756 | 0.7467 | 0.6914 |
| 16 | 0.7436 | 0.7567 | 0.7732 | 0.7578 |
| 17 | 0.8196 | 0.9462 | 0.9331 | 0.8996 |
| 18 | 0.9075 | 0.9440 | 0.8803 | 0.9106 |
| 19 | 0.8889 | 0.9705 | 0.9300 | 0.9298 |
| **平均** | **0.8647** | **0.8950** | **0.8848** | **0.8815** |
| 最小 / 最大 | 0.7436 / 0.9357 | 0.5756 / 0.9705 | 0.7051 / 0.9674 | |

![Dice 長條圖（圖已更新為最終版方法 B）](docs/figures/fig4_dice_bar.png)

![方法比較：A vs B（含 LOO）](docs/figures/fig5_method_compare.png)

### 7.2 泛化能力檢查（leave-one-out）

先驗中心是由 20 張 GT 的平均算出的參數。為了確認不是「記住答案」，對每張影像 i 都用 **排除 i 之後其餘 19 張** 的平均中心重新跑一次：
Capitate 0.8644、Scaphoid 0.8955、Lunate 0.8832，**平均 0.881**，與正式結果（0.8815）幾乎相同。
可以預期在 Demo 的新測試影像（若拍攝與裁切方式相同）上，平均 Dice 大約落在 **0.85–0.88**；若新影像的位置/大小偏離很多（像 15、16 號），個別影像可能降到 0.7 左右。

### 7.3 全部影像視覺化與 GUI 截圖

![全部結果（圖已更新為最終版方法 B）](docs/figures/fig3_results_montage.png)

老師提供的 GUI（`python main.py --xrays Public_20/images --gt Public_20/GT --pred Student_Output`）實際截圖（綠＝GT、紅＝預測）：

以下截圖為最終版（方法 B）的 `Student_Output`：

![GUI 0.png](docs/figures/gui_0.png)
![GUI 15.png](docs/figures/gui_15.png)
![GUI 16.png](docs/figures/gui_16.png)

GUI 的「檢查路徑」也顯示 `Student_Output` 三個資料夾各 20 個 `.npy`、`First mask check: OK`；GUI「匯出 Dice CSV」的格式與本 repo 的 `task1_dice_scores.csv` 相同。

---

## 8. 失敗案例分析與可能的改進

| 影像 | 現象 | 原因 |
|---|---|---|
| 15.png（平均 0.69） | Scaphoid 只抓到一半（0.58） | 唯一的灰階原始檔，整體很暗、對比低；手腕擺位不同（Scaphoid 更細長、更水平，長度超出橢圓先驗 ±25% 的範圍） |
| 16.png（0.76） | 三骨都偏小/偏移 | 整張影像的腕骨比平均位置上移約 50 px，接近搜尋範圍邊緣且受到位移懲罰 |
| 12.png Lunate（0.71） | 只抓到 Lunate 上半 | Lunate 特別大，下半與橈骨關節面重疊，DP 停在重疊區內側的邊上 |
| Capitate 普遍較低 | 右側（尺側）常少一條帶 | Capitate 與 Hamate 緊貼且邊界對比最弱（§5.1 只有 +8.6 灰階） |

可再提升的方向（仍屬傳統方法）：

1. 先偵測橈骨/尺骨或第 3 掌骨等更穩定的地標，讓全域定位對 16 號這類位移更穩健。
2. 允許形狀先驗依影像自動調整長寬比（例如在全域搜尋中多加一個「伸長比」維度），處理 15 號的細長 Scaphoid。
3. 三骨聯合 DP：加入「Lunate 上緣 ≈ Capitate 下緣」等骨間幾何約束。
4. 用多尺度（σ=1,2,3）邊緣融合，或以 Hessian 偵測關節間隙暗線作為額外邊緣證據。

---

## 9. 合規性說明（對應簡報「方法使用規範」）

- ✅ 只使用傳統影像處理：CLAHE、Gaussian 濾波、一階微分邊緣、極座標幾何轉換、動態規劃主動輪廓、匹配式搜尋、凸包。沒有機器學習/深度學習。
- ✅ `segmentation.segment_wrist()` 的輸入 **只有灰階影像**；`segmentation.py` 與 `run_task1.py` 完全不讀 `GT/`。
- ✅ 不依檔名做任何判斷，所有影像使用同一組參數；Demo 新資料可直接執行。
- ✅ GT 只出現在 `evaluate.py`（算 Dice）與 `tools/make_figures.py`（畫比較圖/統計）。
- ℹ️ 先驗參數（3 個中心、3 個橢圓）在開發時參考 Public_20 的統計量決定，屬「演算法開發參考」；leave-one-out 證明不依賴個別影像的 GT。報告中建議如實寫出這一點。

## 10. 報告與 Demo 檢查清單

- [ ] 報告（PDF）：方法 Pipeline（§6.1 圖）、每步驟說明與參數（§6.2、§6.3）、邊緣偵測圖（圖 ④⑤⑦）、最終分割圖、三骨 Dice 表（§7.1）
- [ ] 程式壓縮檔：`segmentation.py`、`run_task1.py`、`evaluate.py`、`core.py`、`main.py`、`requirements.txt`、本文件（說明執行入口）
- [ ] Demo：`python run_task1.py --images <測試資料>/images --out Student_Output_Demo` → `python main.py` 選擇測試資料與 `Student_Output_Demo` 展示
- [ ] 檔名：`VS2026_[學號]_Project.pdf` / `VS2026_[學號]_Project.zip`；繳交期限 2027/1/3 (日) 23:59
