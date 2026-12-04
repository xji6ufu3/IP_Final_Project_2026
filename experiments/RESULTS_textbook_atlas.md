# 實驗結果：教科書方法逐章測試 ＋ Atlas 來源實驗

規劃見 [`PLAN_textbook_atlas.md`](PLAN_textbook_atlas.md)；原始數據在 `results/*.json`，執行紀錄在 `cache/*_log.txt`（後者不進 git）。

**誠實評估原則**：
- 被測影像**從不**出現在它所用的 atlas 裡（leave-one-out，簡稱 LOO）；
- 所有可調參數都以 **4-fold CV** 選擇（15 張選、5 張測）。

**仍有的偏差**：atlas 方法本身的超參數（α、prior width、vote radius）是早期在 20 張上手調的，LOO 只重新估計模板與形狀，所以 LOO 數字仍略為樂觀。

![honest scores](figures/honest_scores.png)

## 1. 總結

| 名次 | 方法 | 誠實 Dice | 相對目前預設 |
|---|---|---|---|
| 1 | 多 atlas（前 9 名單張 atlas 多數決）＋ GrabCut（C2） | **0.9419** | +0.0131（對 LOO 0.9288） |
| 2 | 平均 atlas ＋ GrabCut（C1） | **0.9389** | +0.0101 |
| 3 | 單張 GT atlas（CV 選那一張）＋ GrabCut（C4） | 0.9333 | +0.0045 |
| 4 | 多 atlas 前 9 名多數決，無 GrabCut（A3） | 0.9321 | +0.0033 |
| – | 目前預設：平均 atlas（A0，LOO） | 0.9288 | 基準 |
| – | 不用模板最佳：E5 ＋ generalized Hough（Ch10） | 0.8859 | 首次勝過 classic 0.8815 |

另外，目前繳交的 atlas 輸出（`Student_Output/`，in-sample 0.9340）直接加 GrabCut（band 10、3 次迭代）後是 **0.9413**。

**對「瓶頸」的結論**：
- **atlas 管線**：剩下的誤差主要在輪廓邊界。真正有效的是 **Ch10 graph cut（GrabCut）**，其餘的前處理、邊緣圖、平滑都在 ±0.003 以內。
- **不用模板管線**：瓶頸仍是定位。**Ch10 generalized Hough** 是唯一明顯有幫助的形狀投票特徵。

## 2. A 組：Atlas 從哪裡來？

### 是否用全部 20 張 GT？

是。`atlas/carpal_atlas.npz` 是 20 張的平均；`atlas_tools.build_atlas(range(20))` 可以逐位元重現它（最大差 0）。

### A1：只用一張 GT 當 atlas

做法：對每個 k，只用第 k 張建 atlas（縮放、模板、位移、形狀都只來自這一張），測其餘 19 張。

| 指標 | Dice |
|---|---|
| 隨機挑一張的期望值 | 0.8373 |
| 中位數 | 0.8789 |
| 最好的原型（k=17） | **0.9121** |
| 最差的原型（k=15，唯一的 L 模式影像，外觀異常） | 0.2636 |
| 不用 GT 的 medoid（整體模板與他人平均相關最高，選到 k=0） | 0.9058 |
| 4-fold CV 以 Dice 選 k | **0.9164** |

結論：
- 單張就能做到 0.91，但**選錯參考影像會崩潰**。有 6 張原型會讓某張測試影像 Dice 掉到接近 0，所以挑選方式很重要。
- 不需 GT 的 medoid 挑法（0.9058）已接近最佳原型，是實際可用的策略。

### A2：要幾張 GT 才夠？（隨機抽 10 次）

![few-shot curve](figures/few_shot_curve.png)

| 張數 N | 1 | 2 | 3 | 5 | 10 | 19 |
|---|---|---|---|---|---|---|
| 平均 Dice | 0.8373 | 0.9025 ± 0.027 | 0.9127 ± 0.006 | 0.9218 ± 0.003 | 0.9286 ± 0.004 | 0.9288 |

**約 10 張就飽和**。2 張平均就把「單張的隨機風險」大幅降低。

### A3：多 atlas（不平均，各自分割再投票）

做法：19 個單張 atlas 各跑一次，依各自的 NCC vote 分數排序。這個分數不需 GT。

| 融合方式 | Dice | 最差影像 |
|---|---|---|
| 只取分數最高的一個（atlas selection） | 0.9153 | 0.874 |
| 前 3 名多數決 | 0.9276 | 0.894 |
| 前 5 名多數決 | 0.9298 | 0.889 |
| 前 7 名多數決 | 0.9315 | 0.875 |
| **前 9 名多數決** | **0.9321** | 0.872 |
| 全部 19 個多數決 | 0.9276 | 0.875 |

**不平均、改用多數決融合，勝過平均 atlas（0.9288）**。平均模板會把不同形狀糊在一起，多數決則保留每張的清楚邊界。

### A4：單張 atlas ＋ SIFT 配準（Ch11）

做法：用 SIFT 關鍵點＋RANSAC 求參考影像到新影像的相似轉換，再把參考 GT 形狀轉過去。

結果**失敗**：
- 隨機參考的期望值 0.4775，最好的 k=13 也只有 0.7639；
- 每張影像選 RANSAC 內點最多的參考：0.6902。

原因：X-ray 骨頭內部紋理少、重複結構多，可靠的配對只有 5～10 個，轉換不穩定。NCC 模板比對（Ch12 prototype matching）在這類影像上明顯較好。

### A5：外部先驗資料

| 資料集 | 內容 | 能否用於本題 |
|---|---|---|
| [RAM-W600](https://huggingface.co/datasets/TokyoTechMagicYang/RAM-W600)（[論文](https://arxiv.org/abs/2507.05193)） | 1048 張 PA 手部 X-ray（6 個中心、388 位病人），其中 618 張有 14 塊腕骨像素標註，含 scaphoid、lunate、capitate | **最適合**：可以用外部標註建 atlas，完全不碰 Public_20 GT。但它是 gated dataset，授權 CC BY-NC-SA 4.0，本環境無法下載（HTTP 401），需要你先申請存取 |
| [Valdosta Digital Hand Atlas 子集](https://cs.valdosta.edu/~rpmihail/datasets/bones/index.html) | 80 張；已下載檢查，標註只有 `wholeHand` 38 個外形點 | 沒有腕骨標註，不適用 |
| [GRAZPEDWRI-DX](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC9122976/) | 小兒手腕外傷，標註是骨折等物件的框、線、多邊形 | 不是腕骨遮罩，不適用 |
| [SimTK 腕骨資料庫](https://simtk.org/projects/carpal-database) | 3D CT 腕骨模型 | 可作 3D 形狀先驗，但要投影成 2D，成本高 |

## 3. B 組：教科書方法（atlas LOO 管線，基準 0.9288）

### 前處理（Ch3、Ch4、Ch5、Ch7、Ch9）

| 方法（章） | Dice | 最差影像 | 判定 |
|---|---|---|---|
| gamma 1.5（Ch3） | 0.9299 | 0.903 | 持平（+0.001） |
| Butterworth 高頻強調（Ch4） | 0.9292 | 0.880 | 持平，最差影像變差 |
| median 5×5（Ch3） | 0.9287 | 0.897 | 持平 |
| hist specification＋CLAHE（Ch3） | 0.9287 | 0.898 | 持平 |
| Wiener 5×5（Ch5） | 0.9287 | 0.902 | 持平 |
| unsharp masking k=1（Ch3） | 0.9284 | 0.875 | 持平，最差變差 |
| adaptive median（Ch5） | 0.9281 | 0.898 | 持平 |
| gamma 0.7（Ch3） | 0.9279 | 0.895 | 持平 |
| Haar 小波去雜訊（Ch7） | 0.9272 | 0.885 | 略降 |
| top-hat r=40（Ch9） | 0.9268 | 0.894 | 略降 |
| opening／closing by reconstruction（Ch9） | 0.9264 | 0.895 | 略降 |
| homomorphic filtering（Ch4） | 0.9260 | 0.848 | 下降 |
| high-boost k=2（Ch3） | 0.9259 | 0.848 | 下降 |
| 只做 hist specification（Ch3） | 0.9228 | 0.814 | 下降 |
| 全域 hist equalization（Ch3） | 0.9226 | 0.816 | 下降 |

結論：CLAHE＋Gaussian 已經接近最佳。銳化與全域直方圖方法會放大骨小樑紋理或改變局部對比，對 NCC 模板比對反而不利。

### 邊緣圖（Ch9、Ch10）

| 邊緣圖 | Dice |
|---|---|
| 原本：徑向導數，只取亮→暗方向 | **0.9288** |
| radial＋Canny 平均 | 0.9274 |
| Sobel 梯度強度 | 0.9272 |
| 形態學梯度（Ch9） | 0.9269 |
| LoG／Marr-Hildreth 零交越（Ch10） | 0.9263 |
| Canny（Ch10） | 0.9236 |

原本的徑向導數本身就是「沿射線方向、有極性的一階導數」，資訊量已涵蓋這些 2-D 邊緣算子。

### 後處理（Ch9、Ch10、Ch11）

| 方法（章） | Dice | 最差影像 |
|---|---|---|
| **GrabCut graph cut，band 10（Ch10）** | **0.9389** | **0.910** |
| GrabCut graph cut，band 5（Ch10） | 0.9368 | 0.907 |
| Fourier descriptor 保留 12／8／6／4 個諧波（Ch11） | 0.9288／0.9287／0.9280／0.9248 | 0.899 |
| opening＋closing，r = 3／7（Ch9） | 0.9288 | 0.899 |
| marker watershed，保留重疊（Ch10） | 0.9179 | 0.884 |
| marker watershed，互斥標籤（Ch10） | 0.8787 | 0.844 |
| region growing，k = 1.5／2.5（Ch10） | 0.8641／0.8581 | 0.828 |
| 2 類 k-means（Ch10） | 0.7408 | 0.450 |

GrabCut 的 band／迭代次數以 4-fold CV 選擇，四折都選 band 10。各設定在 20 張上的平均：

| band | 5 | 10 | 15 | 20 |
|---|---|---|---|---|
| Dice | 0.937 | **0.939** | 0.930 | 0.914 |

**為什麼 GrabCut 有效，其他方法無效**：
- GrabCut 以 atlas 輪廓為起點：內縮 10 px 為「確定前景」、外擴 10 px 以外為「確定背景」，只在 ±10 px 的窄帶內，以 GMM 灰階模型＋min-cut 決定邊界。
- 它同時利用「區域統計」與「邊界對比」，而且被限制在窄帶內，所以**不會漏到重疊的鄰骨**。
- watershed、region growing、k-means、Chan–Vese 沒有這個限制，就會漏出去。watershed 的互斥標籤也和 GT 10–16% 的重疊面積衝突。

## 4. B 組：教科書方法（不用模板管線，基準 bilateral＋E5 = 0.8785）

| 新增項（章） | CV Dice | 最差影像 | 在 20 張上選權重（參考） |
|---|---|---|---|
| **generalized Hough 投票（Ch10）**：Canny 邊緣沿梯度方向，對先驗橢圓中心投票 | **0.8859** | 0.772 | 0.8928 |
| Gaussian Bayes 候選分類器（Ch12）：在訓練折內以 GT 標「好候選」訓練，**僅研究對照** | 0.8848 | 0.754 | – |
| GHT＋Hu moments | 0.8763 | 0.658 | 0.8922 |
| Hu moments 形狀距離（Ch11） | 0.8288 | 0.079 | 0.8648 |
| granulometry 尺度估計（Ch9） | 估計值與真實骨頭大小相關係數只有 0.42，太粗，未納入 | – | – |

此外，GrabCut 套在不用模板的結果上：
- E5：0.8795 → 0.8831；
- classic：0.8815 → 0.8828。

改善很小，因為這條管線的誤差主要是定位錯，而不是邊界錯。

## 5. 未來可優化方向（依預期效益排序）

1. **把 GrabCut 加進繳交流程**（`carpal_atlas.py` 最後一步）。
   - LOO 從 0.9288 → 0.9389；目前輸出從 0.9340 → 0.9413。
   - 屬教科書 Ch10 graph cuts，符合作業要求，改動小。
2. **改用多 atlas 融合**：存 20 個單張 atlas（只有灰階模板與形狀，沒有遮罩），前 9 名多數決＋GrabCut，LOO 0.9419。
   - 代價：執行時間約 ×20（每張約 40 秒）。可先用整體模板 NCC 篩掉一半原型來加速。
3. **加權融合**：用局部 NCC 或 vote 分數加權投票，取代單純多數決（類似 STAPLE、局部加權投票），可望再提升且減少最差影像的損失。
4. **允許重疊的 graph cut**：三塊骨頭一起做多標籤 graph cut，並允許重疊標籤（Vu & Manjunath 的形狀先驗 graph cuts），解決逐骨 GrabCut 互不協調的問題。
5. **外部先驗（RAM-W600）**：取得存取權後，用外部 618 張標註建 atlas，Public_20 就變成完全獨立的測試集，最符合「GT 只供評估」的精神，也能檢驗泛化能力。
6. **不用模板管線**：
   - 把 GHT 的橢圓 R-table 換成更真實的形狀（例如 Fourier descriptor 低頻形狀）；
   - 把 GHT 與 pictorial structure 做成聯合投票；
   - 再接 GrabCut。
7. **超參數也做 LOO／CV**：α、prior width 等目前是在 20 張上手調的。把它們放進 CV 迴圈，才能得到完全無偏的估計。
8. **配準改用灰階式方法**：SIFT 在 X-ray 上失敗，可改試 ECC（`cv2.findTransformECC`，強度最佳化配準），作為單張 atlas 的定位或細配準。
9. **異常影像偵測**：image 15（L 模式、對比異常）一旦被當成參考就會崩潰。可以用 atlas vote 分數或直方圖距離自動排除這類原型或影像。

## 6. 重現

```bash
python experiments/atlas_experiments.py a0      # A0 平均 atlas LOO
python experiments/atlas_experiments.py a1      # A1 單張 atlas 20x20（約 6 分鐘，4 核）
python experiments/atlas_experiments.py a3      # A3 多 atlas 融合（需 a1）
python experiments/atlas_experiments.py a2      # A2 少樣本曲線
python experiments/atlas_experiments.py a4      # A4 SIFT 配準
python experiments/textbook_experiments.py post # B 組後處理（還有 edge、prep）
python experiments/textbook_tf_experiments.py bilateral   # 不用模板管線＋GHT／Hu／Bayes
python experiments/combo_experiments.py c1      # C 組 GrabCut 組合（還有 c2、c3、c4）
```
