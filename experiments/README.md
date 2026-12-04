# 不使用平均模板（template-free）的實驗紀錄

> **第二輪實驗**（教科書方法逐章測試、單張／少樣本／多 atlas、GrabCut 組合）：見 [`PLAN_textbook_atlas.md`](PLAN_textbook_atlas.md) 與 [`RESULTS_textbook_atlas.md`](RESULTS_textbook_atlas.md)。

本資料夾是**研究用程式碼**，不屬於作業繳交的 `run_task1.py` 流程。目標是回答：

> 如果不使用由 GT 平均得到的 atlas 模板，只用影像處理方法，能不能比目前結果更好？

所有實驗都在 Public_20 的 20 張影像上進行。GT 只用在兩個地方：
- 離線計算每個候選輪廓的 Dice（評分用）；
- 交叉驗證（cross-validation, CV）時挑選權重。

任何選擇規則都**不會**讀取 Dice 或 GT。

## 1. 比較基準

| 方法 | 是否用到 GT 衍生資訊 | Capitate | Scaphoid | Lunate | 平均 | 最差影像 |
|---|---|---|---|---|---|---|
| Classic（`segmentation.py`，手調參數） | 參數是看 20 張手調 | 0.8647 | 0.8950 | 0.8848 | **0.8815** | 0.691 |
| Atlas（`carpal_atlas.py`，目前預設） | 平均模板＋平均形狀 | 0.9339 | 0.9231 | 0.9450 | **0.9340** | 0.888 |
| Atlas leave-one-out（誠實估計） | 模板不含被測影像 | 0.9258 | 0.9229 | 0.9377 | **0.9288** | 0.899 |

## 2. 實驗框架（`common.py`）

**候選產生**：對每張影像、每塊骨頭，在 classic 名目中心附近產生候選輪廓。
- 平移格點：dx −60…60、dy −72…60，間隔 6 px。
- 形狀先驗尺度：0.85／0.95／1.05／1.15／1.25。
- 共 2415 個候選；每個候選都用 classic 的 DP 閉合輪廓（polar 展開＋徑向亮→暗邊緣）求解。

**前處理變體**（都先做 CLAHE）：

| 變體 | 方法 |
|---|---|
| `gauss2` | Gaussian σ=2 |
| `pm` | Perona–Malik 各向異性擴散 |
| `multiscale` | σ=1.5／2.5／3.5 的邊緣平均 |
| `bilateral` | 雙邊濾波 |

**每個候選的特徵**（只來自影像）：
- DP 邊緣能量；
- GICOV（gradient inverse coefficient of variation）；
- 內外環亮度對比；
- 極點與區域重心距離。

**候選集合的上限（oracle：每塊骨頭挑 Dice 最高的候選）與「直接取邊緣能量最大」的比較**：

| 變體 | oracle（C / S / L） | 直接取能量最大（C / S / L） |
|---|---|---|
| gauss2 | 0.911 / 0.938 / 0.958（平均 0.936） | 0.601 / 0.755 / 0.541 |
| multiscale | 0.910 / 0.937 / 0.959 | 0.584 / 0.763 / 0.569 |
| bilateral | 0.910 / 0.938 / 0.957 | 0.573 / 0.803 / 0.665 |

→ **好的候選其實已經在集合裡（≈0.936，與 atlas 同級），困難完全在「怎麼選」**。原因是骨頭互相重疊，鄰骨與重疊區的邊緣常比真正的輪廓更強。

## 3. 實驗與結果

除非另外標明，分數都是 **4-fold CV**：
- 每折用 15 張選權重、測另外 5 張；
- 「all」欄是用 20 張選權重並在同一批影像上測，偏樂觀，只供參考。

### E0／E3／E4：每塊骨頭獨立選擇（`select_experiments.py`）

選擇分數：U = DP 能量 + w_g·GICOV + w_c·對比 − w_p·極點距離 − w_a·離名目中心距離²。

| 變體 | E0 只用能量＋位置錨 | E3 +GICOV | E4 +區域對比 |
|---|---|---|---|
| gauss2 | 0.8433 | 0.8433 | 0.8433 |
| pm | 0.8436 | 0.8436 | 0.8436 |
| multiscale | 0.8262 | 0.8237 | 0.8262 |
| bilateral | 0.8404 | 0.8404 | 0.8404 |

CV 幾乎每折都選 w_g = w_c = 0：**GICOV 與區域對比沒有額外資訊**，因為重疊區本身亮且邊緣一致，兩個特徵都偏好錯的候選。

### E5：pictorial structure 樹狀模型（Capitate → Scaphoid, Lunate）

- 一元項同上；
- 二元項 = 相對位移偏離名目幾何（σ = 20 px）＋相對尺度差；
- 精確解：以 Capitate 為根做 max-product。

| 變體 | CV 平均 | C / S / L | CV 最差影像 | all |
|---|---|---|---|---|
| gauss2 | 0.8486 | 0.832 / 0.878 / 0.836 | 0.065 | 0.8852 |
| pm | 0.8434 | 0.826 / 0.879 / 0.825 | 0.078 | 0.8845 |
| multiscale | 0.8475 | 0.831 / 0.879 / 0.833 | 0.065 | 0.8876 |
| **bilateral** | **0.8785** | 0.863 / 0.914 / 0.858 | **0.788** | 0.8845 |

### E7：星狀星座＋局部形變（`constellation_experiment.py`）

- 三塊骨頭共用一組平移與縮放，就是 classic 的 rigid 星座搜尋；
- 每塊骨頭還能在半徑 R 格內各自微調；
- 內層 max 用分數圖的 max-filter（generalized distance transform）一次算完。

另外加一種「保守 CV」：訓練折選 0.5·平均 + 0.5·最差 3 張平均最高的權重。

| 變體 | CV 平均 | CV 最差影像 | 保守 CV | 保守 CV 最差 | all（最佳權重） |
|---|---|---|---|---|---|
| gauss2 | 0.8468 | 0.071 | 0.8468 | 0.071 | **0.8913** |
| pm | 0.8586 | 0.615 | 0.8497 | 0.062 | 0.8870 |
| multiscale | 0.8319 | 0.076 | 0.8715 | 0.612 | 0.8886 |
| bilateral | 0.8444 | 0.062 | 0.8739 | 0.747 | 0.8859 |

- 以 gauss2 為例：R = 0（純 rigid，等同 classic 的星座）＝ 0.8844；最佳 R = 3 ＝ 0.8913。
- 但 CV 不穩定：只要某一折選到較弱的位置錨（w_a = 0.05），影像 1 的整個星座就會滑到錯的位置（Dice ≈ 0.07）。

### E6：彈性橢圓局部精修（`refine_experiment.py`）

在選出的位置附近再搜尋：
- 中心 ±6 px；
- 橢圓角度 ±15°；
- 長短軸比 0.85～1.15。

| 起點 | 精修前 | 精修後 |
|---|---|---|
| bilateral／E5 | 0.8785 | 0.8703 |
| bilateral／E7 | 0.8444 | 0.8339 |
| gauss2／E7 | 0.8468 | 0.8370 |

20 張中只有約 4 張變好。邊緣能量最大不等於 GT 輪廓，更多自由度反而更容易貼到鄰骨。

### E8：Morphological active contours（`morphsnake_experiment.py`）

自行用 numpy＋OpenCV 實作 MorphGAC 與 MorphACWE（morphological Chan–Vese），以 E7 輪廓為初始值：

| 設定（gauss2） | 平均 | 設定（bilateral） | 平均 |
|---|---|---|---|
| 不精修 | 0.8483 | 不精修 | 0.8456 |
| GAC balloon +1 | 0.8395 | GAC balloon +1 | 0.8277 |
| GAC balloon 0 | 0.8472 | GAC balloon 0 | 0.8445 |
| GAC balloon −1 | 0.7796 | GAC balloon −1 | 0.7870 |
| ACWE 10 次 | 0.8055 | ACWE 10 次 | 0.8088 |
| ACWE 20 次、平滑 2 | 0.7623 | ACWE 20 次、平滑 2 | 0.7703 |

區域式模型（Chan–Vese）在重疊骨頭上會漏到鄰骨或重疊區，結果明顯變差；邊緣式 GAC 最多只能持平。

## 4. 結論

1. **不使用平均模板時，誠實（CV）的最佳結果是 bilateral＋E5 pictorial = 0.8785**，最差影像 0.788。
   - 這和手調參數的 classic（0.8815，參數是看 20 張調的，沒有 CV）同級；
   - 明顯低於 atlas（0.9340；leave-one-out 0.9288）。
2. **在同一批 20 張上選權重**，template-free 最高是 E7 gauss2 = 0.8913，比 classic 高約 1 個百分點，但這個數字偏樂觀。
3. 候選集合的上限約 0.936：瓶頸是**定位與選擇**，不是輪廓擬合。GICOV、區域對比、morphological snakes、彈性橢圓精修都沒有解決這個問題。
4. 文獻上提升重疊腕骨分割的方法，幾乎都加入了某種**形狀或外觀的先驗**：
   - Su et al. 2018 的 prior model；
   - Vu & Manjunath 的 shape-prior graph cuts。
   這也是 atlas 方法能拉開差距的原因。在只能用影像處理、又不得使用平均模板的限制下，本實驗沒有找到能穩定超越 classic 的方法；**因此作業的預設方法維持 atlas，classic 為不用模板的對照組**。

## 5. 參考文獻

- Felzenszwalb, P. F., & Huttenlocher, D. P. (2005). Pictorial structures for object recognition. *International Journal of Computer Vision*, 61(1), 55–79。E5／E7 的樹狀／星狀模型與 distance-transform 解法。
- Márquez-Neila, P., Baumela, L., & Álvarez, L. (2014). A morphological approach to curvature-based evolution of curves and surfaces. *IEEE TPAMI*, 36(1), 2–17。E8 的 MorphGAC／MorphACWE。
- Dong, G., Ray, N., & Acton, S. T. (2005). Intravital leukocyte detection using the gradient inverse coefficient of variation. *IEEE Transactions on Medical Imaging*, 24(7), 910–924。E3 的 GICOV 特徵。
- Chan, T. F., & Vese, L. A. (2001). Active contours without edges. *IEEE Transactions on Image Processing*, 10(2), 266–277。
- Perona, P., & Malik, J. (1990). Scale-space and edge detection using anisotropic diffusion. *IEEE TPAMI*, 12(7), 629–639。
- Su et al. (2018). Delineation of carpal bones from hand X-ray images through prior model, and integration of region-based and boundary-based segmentations. *IEEE Access*，DOI 10.1109/ACCESS.2018.2815031。[IEEE Xplore](https://ieeexplore.ieee.org/document/8352401)
- Vu, N., & Manjunath, B. S. Shape prior segmentation of multiple objects with graph cuts（允許重疊標籤的形狀先驗 graph cuts）。[UCSB Vision Lab](https://vision.ece.ucsb.edu/node/496)

## 6. 重現方式

```bash
# 1) 產生四種前處理的候選快取（約 12 分鐘，4 核；快取在 experiments/cache/，不進 git）
python experiments/select_experiments.py          # 會自動建快取並跑 E0/E3/E4/E5
python experiments/constellation_experiment.py gauss2 pm multiscale bilateral   # E7
python experiments/refine_experiment.py bilateral E5_pictorial                  # E6
python experiments/morphsnake_experiment.py bilateral                           # E8
```

結果寫在 `experiments/results/*.json`：

| 欄位 | 內容 |
|---|---|
| `cv_mean` | CV 平均 |
| `cv_per_bone` | CV 各骨頭平均 |
| `cv_per_image` | CV 每張影像分數 |
| `fold_configs` | 每一折選到的權重 |
| `all_mean`、`all_config` | 在 20 張上選權重的參考值 |
