# 實驗規劃：教科書方法逐章檢查 ＋ Atlas 來源實驗

> 教科書：Gonzalez & Woods, *Digital Image Processing*, 4th ed.（DIP4E）。
> 目前狀態：
> - atlas 方法 0.9340（leave-one-out，簡稱 LOO：0.9288）；
> - 不用模板的最佳方法 0.8785（CV）；
> - classic 0.8815。
> 先前已知的瓶頸：不用模板時，好的候選輪廓已在候選集合裡（oracle ≈ 0.936），困難在**定位／挑選**，因為骨頭重疊（GT 中重疊約占骨頭面積 10–16%，最多 25%）。用 atlas 時定位已大致正確，剩下的是**輪廓精度**。

## 0. 先回答：atlas 是怎麼做的？

是的，`atlas/carpal_atlas.npz` 由 Public_20 的**全部 20 張** X-ray 與 GT 製作，步驟如下：
1. 以三骨總面積把每張影像縮放到相同大小；
2. CLAHE＋Gaussian 後，平均三骨中心周圍的灰階，得到整體模板與三個骨頭模板；
3. 平均三骨中心相對位移與徑向形狀 r(θ)。

因為所有 20 張都參與製作，**0.9340 是 in-sample 分數**；誠實的估計是 LOO 0.9288，也就是每次用另外 19 張製作 atlas、去測第 20 張。

## 1. 教科書逐章檢查

說明：
- 「瓶頸」欄：L＝解決定位／挑選；C＝改善輪廓精度。
- 「測」欄：✔＝本輪實驗會實作；○＝已做過；✘＝不適用，附理由。

| 章 | 節 | 方法 | 對本題的作用 | 瓶頸 | 測 |
|---|---|---|---|---|---|
| 1 | 全章 | 概論 | 流程架構 | – | ✘ 概念章 |
| 2 | 像素關係、距離 | 連通性、距離量測 | 已用於連通元件、星座距離懲罰 | – | ○ |
| 2 | 基本數學工具 | 影像算術、幾何空間轉換（affine） | 樣板對齊、atlas 配準 | L | ✔ 用於 A、B7 |
| 3 | 強度轉換 | gamma／log 轉換 | 拉開骨頭與軟組織對比 | L/C | ✔ B1 |
| 3 | 直方圖處理 | equalization、**histogram specification（matching）**、CLAHE | 讓不同曝光的影像灰階分布一致，有利 NCC | L | ✔ B1（CLAHE ○） |
| 3 | 空間濾波 | Gaussian、median、Laplacian、**unsharp masking／high-boost**、Sobel | 平滑與銳化邊緣 | C | ✔ B1（Gaussian ○） |
| 4 | 頻域濾波 | Butterworth／Gaussian 低通、高通 | 與空間濾波等價 | C | ✔ B2（高頻強調） |
| 4 | 選擇性濾波 | **homomorphic filtering** | 去除軟組織厚度造成的照度不均 | L | ✔ B2 |
| 4 | FFT | 以 FFT 計算相關 | 與 cv2.matchTemplate 數學等價，只影響速度 | – | ✘ 同結果 |
| 5 | 雜訊模型、空間濾波還原 | adaptive median、adaptive local noise reduction、geometric mean | X-ray 量子雜訊 | C | ✔ B3 |
| 5 | Wiener／CLS 濾波 | 逆捲積 | 需要退化函數 PSF，本資料未知；只試 Wiener 去雜訊 | C | ✔ B3（只試 Wiener） |
| 5 | 投影重建 | Radon／CT 重建 | 輸入不是投影資料 | – | ✘ |
| 6 | 彩色 | 色彩模型、pseudocolor | 影像為灰階；pseudocolor 只用於視覺化 | – | ✘（只用於 GUI） |
| 7 | 小波 | Haar／DWT 多解析度、小波去雜訊 | 粗到細定位、去雜訊 | L/C | ✔ B4 |
| 8 | 壓縮、浮水印 | – | 與分割無關 | – | ✘ |
| 9 | 二值形態學 | erosion／dilation、opening／closing、hole filling | 修整遮罩 | C | ✔ B5 |
| 9 | 形態學重建 | opening by reconstruction、**h-maxima／regional maxima** | 找亮骨塊當 marker | L | ✔ B5 |
| 9 | 灰階形態學 | **top-hat／bottom-hat**、形態學梯度、granulometry | 去背景、邊緣圖、估計骨頭大小（尺度） | L/C | ✔ B5 |
| 10 | 點、線、邊緣偵測 | Sobel、**LoG（Marr-Hildreth）**、**Canny** | 取代徑向導數的邊緣圖 | C | ✔ B6 |
| 10 | Hough | 直線／圓 Hough、**generalized Hough transform** | 以形狀投票定位，不必用灰階模板 | L | ✔ B6 |
| 10 | 閾值化 | Otsu、multi-Otsu、variable（local）thresholding | 分出骨頭與軟組織，求腕部區域 | L | ✔ B6 |
| 10 | 區域成長、分裂合併 | region growing | 從中心長出骨頭 | C | ✔ B6 |
| 10 | 聚類、超像素 | k-means、SLIC | 灰階分群 | C | ✔ B6（k-means） |
| 10 | Graph cuts | min-cut 分割（以 OpenCV GrabCut 實作） | 從預測遮罩初始化後修正邊界 | C | ✔ B6 |
| 10 | Watershed | **marker-controlled watershed** | 三骨＋背景 marker 在梯度圖分水嶺；缺點是結果互斥，GT 有 10–16% 重疊 | C | ✔ B6 |
| 10 | 動態分割 | motion | 靜態影像 | – | ✘ |
| 11 | 邊界前處理 | 邊界追蹤、chain code、多邊形近似 | 輪廓表示 | – | ○ |
| 11 | 邊界描述子 | **Fourier descriptors** | 低頻截斷平滑輪廓、形狀相似度 | C | ✔ B7 |
| 11 | 區域描述子 | 面積、偏心率、**moments（Hu）** | 候選形狀合理性評分 | L | ✔ B7 |
| 11 | PCA | 形狀 PCA（ASM） | 已試，只增加約 0.002 | C | ○ |
| 11 | SIFT | **關鍵點＋RANSAC 仿射配準** | 把單張參考影像（含 GT）配準到新影像 | L | ✔ B7、A |
| 12 | Prototype matching | minimum-distance、correlation | 即 NCC 模板比對 | L | ○ |
| 12 | Bayes 分類器 | 像素或候選分類 | 需要用 GT 訓練，屬灰色地帶；只做研究對照，不放入繳交碼 | L | ✔ B8（研究用） |
| 12 | 類神經網路、CNN | 深度學習 | 作業要求傳統影像處理 | – | ✘ 作業不允許 |

## 2. A 組：Atlas 來源實驗（回答「只用一張 GT 當模板」等問題）

共用工具 `experiments/atlas_tools.py`：
- `build_atlas(ids)` 用指定影像的 GT 建 atlas，格式與 `carpal_atlas.npz` 相同；
- 先驗證 `build_atlas(全部 20 張)` 與現有 npz 一致。

| 編號 | 實驗 | 作法 | 評估（全部是被測影像不在 atlas 內的誠實分數） |
|---|---|---|---|
| A0 | 平均 atlas LOO | 每張用其餘 19 張建 atlas | 重現 0.9288 作為基準 |
| A1 | **單張 GT atlas** | 對每個 k = 0…19，只用第 k 張建 atlas，測其餘 19 張，得 20×20 Dice 矩陣 | 每個 k 的平均；最好／中位數／最差原型 |
| A1-sel | 如何挑那一張？ | (a) 隨機一張的期望值；(b) **不需 GT 的 medoid**：與其他影像整體灰階 NCC 平均最高的那張；(c) 4-fold CV 用 Dice 選 k | 三種挑法的誠實分數 |
| A2 | 少樣本學習曲線 | N = 1, 2, 3, 5, 10, 19 張平均建 atlas，每個 N 隨機抽 10 次 | 平均 Dice 對 N 的曲線，回答「需要幾張 GT」 |
| A3 | **多 atlas（不平均）** | 19 個單張 atlas 都跑一次：(a) atlas selection，選 vote 分數最高者；(b) label fusion，前 k 個 atlas 的遮罩多數決 | 與 A0 的 0.9288 比較 |
| A4 | 單張 atlas＋SIFT 配準 | 用 SIFT＋RANSAC 求參考影像到新影像的 affine，再把參考 GT 形狀轉過去，接著做 DP 輪廓 | 與 A1 比較 |
| A5 | **外部先驗資料** | RAM-W600（Hugging Face，618 張成人 PA 手部 X-ray，含 scaphoid、lunate、capitate 像素標註，授權 CC BY-NC-SA 4.0，需申請存取）：用外部標註建 atlas（左手鏡像成右手、尺度正規化），測 Public_20 全部 20 張 | 完全不用 Public_20 GT 的分數；**需使用者先在 HF 取得存取權並提供 token** |

其他找到但不適用的外部資料：
- Valdosta Digital Hand Atlas 子集：只有整隻手 38 個外形點，沒有腕骨標註；
- GRAZPEDWRI-DX：小兒骨折偵測框，不是腕骨遮罩；
- SimTK 腕骨 CT 模型：3D CT，不是 X-ray。

## 3. B 組：教科書方法實驗

每個方法套到兩條管線上：
- **管線 T（不用模板）**：bilateral＋E5 pictorial，基準 CV 0.8785。
  - 前處理類方法：重建候選快取後重跑 E5，用 4-fold CV。
  - 後處理類方法：在 E5 選出的輪廓上修正。
- **管線 A（atlas，A0 LOO 版）**：基準 0.9288。
  - 前處理類方法：替換 preprocess 後重跑 LOO。
  - 後處理類方法：在 LOO 結果上修正。

| 編號 | 方法（章） | 套用方式 |
|---|---|---|
| B1 | 直方圖匹配、gamma、unsharp／high-boost（Ch3） | 前處理 |
| B2 | homomorphic filtering、Butterworth 高頻強調（Ch4） | 前處理 |
| B3 | adaptive median、Wiener 去雜訊（Ch5） | 前處理 |
| B4 | Haar 小波去雜訊（Ch7） | 前處理 |
| B5 | top-hat 去背景、形態學梯度邊緣圖、granulometry 尺度估計、h-maxima marker（Ch9） | 前處理、定位 |
| B6 | Canny／LoG 邊緣圖、Otsu 腕部區域定位、generalized Hough 定位、marker watershed、GrabCut（graph cut）、region growing、k-means（Ch10） | 定位、輪廓 |
| B7 | Fourier descriptor 輪廓平滑、Hu moments 候選評分（Ch11） | 後處理、挑選 |
| B8 | Bayes 候選分類器（Ch12） | 挑選（研究對照，不放入繳交碼） |

## 4. 評估規則

- 參數（權重、閾值）一律用 **4-fold CV**（同前：test = idx[f::4]）或 LOO 選，不在測試影像上調。
- 報告每骨平均、整體平均、最差影像，並與基準比較；改善小於 0.003 視為無差異。
- 所有結果存到 `experiments/results/*.json`，摘要寫進 `experiments/README.md`。
- 若有方法在誠實評估下勝過現有預設方法，才考慮改進 `run_task1.py`，並同步更新報告。
