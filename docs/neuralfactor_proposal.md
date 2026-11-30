# NeuralFactor: Nonlinear Financial Factor Interaction & Conditional Intelligence Engine

## 1. Executive Summary & Triết lý cốt lõi

### 1.1. Bối cảnh & Vấn đề thực tế
Trong Quantitative Finance truyền thống, các mô hình định giá nhân tố kinh điển (như Fama-French 3/5 factors, Carhart 4 factors, hay mô hình hồi quy OLS/Ridge) đều dựa trên giả định **tuyến tính (linear)**:

```math
r_{i, t+1} = \alpha_i + \sum_{k=1}^K \beta_{i,k} \cdot f_{k,t} + \epsilon_{i, t+1}
```

Tuy nhiên, thị trường tài chính là một hệ thống phi tuyến thích nghi phức tạp (complex adaptive non-linear system):
1. **Factor Interaction không tuyến tính:** Một cổ phiếu có *Momentum* cao không đồng nghĩa sẽ tiếp tục tăng, trừ khi nó đồng thời đi kèm *Thanh khoản dồi dào (High Liquidity)* và *Độ biến động thấp (Low Volatility)*.
2. **Ngữ cảnh thị trường chi phối (Market Regimes):** Một factor hoạt động vượt trội trong chu kỳ thanh khoản nới lỏng (Bull / Low Volatility) có thể suy yếu hoặc đảo chiều trong chu kỳ thắt chặt / bán tháo (Bear / High Volatility).

### 1.2. Lợi thế bản chất của Deep Learning (Unfair Advantage)
Thay vì dùng Deep Learning để làm bài toán "dự báo giá ngày mai" ($P_{t+1}$ từ chuỗi OHLCV ngắn hạn - nơi có tỷ lệ tín hiệu trên nhiễu Signal-to-Noise cực thấp), **NeuralFactor** khai thác đúng điểm mạnh của Neural Network:
* **Học biểu diễn phi tuyến liên tục (Representation Learning).**
* **Khám phá tương tác đặc trưng bậc cao (Explicit & Implicit Feature Crosses).**
* **Mô hình hóa hàm số thích nghi theo ngữ cảnh (Context-Conditioned Functions):**

```math
\hat{r}_{i, t+1} = f_\theta(X_{i, t}, Z_t)
```

*Trong đó:*
* `X_{i, t}` $\in \mathbb{R}^K$: Vector factor đặc trưng của tài sản $i$ tại ngày $t$.
* `Z_t` $\in \mathbb{R}^M$: Vector ngữ cảnh vĩ mô / chế độ thị trường tại ngày $t$.
* `\hat{r}_{i, t+1}`: Lợi nhuận kỳ vọng (forward return) hoặc điểm số Alpha tương đối.

---

## 2. Bốn Module Sản Phẩm Độc Lập

NeuralFactor được thiết kế theo dạng **modular hóa hoàn toàn**. Mỗi module có Input, Output, Cơ chế toán học và Giá trị ứng dụng riêng biệt.

```mermaid
flowchart TD
    subgraph Data Layer
        A["Cross-Sectional Factor Engine (X_it)"] --> Preprocess
        B["Macro Context & Market Regime (Z_t)"] --> Preprocess
        Preprocess["Point-in-Time Purged Scaling"]
    end

    subgraph Core Neural Engine
        Preprocess --> M1["Module A: Factor Interaction Discovery"]
        Preprocess --> M2["Module B: Conditional Factor Intelligence"]
        M1 & M2 --> M3["Module C: Neural Cross-Sectional Ranking"]
    end

    subgraph Execution & Portfolio
        M3 --> M4["Module D: Neural Factor Portfolio Engine"]
        M4 --> Sim["Realistic Vectorized Backtest with Costs"]
    end
```

---

### Module A: Factor Interaction Discovery
* **Mục tiêu:** Tự động phát hiện các cặp/nhóm factor có tương tác phi tuyến mạnh và mang lại năng lực dự báo cao nhất (Predictive Power).
* **Input:** Ma trận factor $X_t \in \mathbb{R}^{N \times K}$ của $N$ tài sản tại thời điểm $t$.
* **Cơ chế tính toán:**
  * Sử dụng cấu trúc **Deep & Cross Network (DCN-v2)** hoặc **Bilinear Interaction Layer**.
  * Phân rã gradient và attribution (Integrated Gradients / Path-based Shapley) để đo mức độ đóng góp tương tác giữa factor $f_a$ và factor $f_b$:

```math
\text{Interaction}(f_a, f_b) = \mathbb{E} \left[ \left| \frac{\partial^2 \hat{r}}{\partial f_a \partial f_b} \right| \right]
```

* **Output độc lập:**
  * Heatmap ma trận tương tác nhân tố (Factor Interaction Strength Matrix).
  * Xếp hạng các tổ hợp (ví dụ: `Momentum 12M` $\otimes$ `Amihud Illiquidity` tạo ra Alpha IC cao hơn khi đứng riêng rẽ).
  * Out-of-Sample Information Coefficient ($IC$) của từng tổ hợp nhân tố.

---

### Module B: Conditional Factor Intelligence
* **Mục tiêu:** Xác định xem một factor (hoặc tổ hợp factor) hoạt động mạnh hay suy yếu trong điều kiện thị trường nào (Regime-based Dynamic Sensitivity).
* **Input:**
  * Vector đặc trưng nhân tố tài sản $X_{i, t}$ (Momentum, Volatility, Value, Quality...).
  * Vector trạng thái thị trường $Z_t$ (Độ dốc đường cong lợi suất, VIX/Biến động thị trường, Trạng thái thanh khoản, Khoảng cách giá đến SMA200 của chỉ số Index).
* **Cơ chế tính toán:**
  * Sử dụng mạng **FiLM (Feature-wise Linear Modulation)** hoặc **Context Gating**:

```math
\gamma(Z_t), \beta(Z_t) = \text{MLP}_{\text{gate}}(Z_t)
```
```math
\tilde{X}_{i, t} = \gamma(Z_t) \odot X_{i, t} + \beta(Z_t)
```

  * Vector $Z_t$ điều chỉnh trực tiếp scale $(\gamma)$ và shift $(\beta)$ của từng nhân tố $X_{i, t}$.
* **Output độc lập:**
  * Biểu đồ độ nhạy: Factor Sensitivity curve theo từng biến số vĩ mô.
  * Phân nhóm hiệu quả theo Regime: Factor nào hiệu quả trong Bull / Bear / High Vol / Low Liquidity.
  * Dynamic Factor Weights: Trọng số nhân tố thích nghi theo thời gian thực.

---

### Module C: Neural Cross-Sectional Ranking
* **Mục tiêu:** Tạo ra điểm số Alpha ($Z$-score chuẩn hóa) cho toàn bộ tài sản trong universe tại mỗi ngày giao dịch $t$, phục vụ xếp hạng cổ phiếu.
* **Input:** Toàn bộ tensor $X_t \in \mathbb{R}^{N \times K}$ và $Z_t \in \mathbb{R}^M$.
* **Cơ chế tính toán:**
  * Cross-Sectional Neural Network với hàm loss tối ưu trực tiếp cho xếp hạng:

```math
\mathcal{L}_{\text{Rank}} = 1 - \rho_{\text{Spearman}}(\hat{y}_t, y_t)
```

  * Hoặc dùng **Softmax ListNet Ranking Loss** để penalize sai lệch thứ hạng cổ phiếu top/bottom.
* **Output độc lập:**
  * Bảng xếp hạng Cross-sectional Alpha Scores ($[0, 1]$ hoặc chuẩn hóa $Z$-score).
  * Decile Spread Performance: Đánh giá lợi nhuận phân vị (từ Quintile 1 - Top mua đến Quintile 5/10 - Bottom bán).

---

### Module D: Neural Factor Portfolio Engine
* **Mục tiêu:** Chuyển đổi điểm số xếp hạng Alpha thành tỷ trọng danh mục tối ưu, cân đối giữa lợi nhuận kỳ vọng và rủi ro/chi phí giao dịch.
* **Input:** Alpha Scores từ Module C, Ma trận phương sai hiệp phương sai dự phóng $\Sigma_t$, Ma trận chi phí giao dịch $C_t$.
* **Cơ chế tính toán:**
  * Long/Short Quantile Portfolio (Top 20% Long, Bottom 20% Short) hoặc Long-Only Benchmark-Constrained.
  * Tối ưu hóa Markowitz mở rộng có kiểm soát Turnover và Factor Neutrality:

```math
\max_{w} \left( w^T \hat{\alpha} - \frac{\lambda}{2} w^T \Sigma w - \kappa \|w - w_{\text{prev}}\|_1 \right)
```

* **Output độc lập:**
  * Target Portfolio Weights ($w_t$).
  * Backtest PnL sau chi phí (Slippage + Transaction Fee).
  * Chỉ số định lượng: Sharpe Ratio, Sortino Ratio, Maximum Drawdown, Turnover Rate hàng tháng.

---

## 3. Kiến Trúc Mô Hình PyTorch Khuyến Nghị

Để dung hòa giữa khả năng biểu diễn phi tuyến và tính giải thích được (Explainability), kiến trúc đề xuất cho NeuralFactor là sự kết hợp giữa **Cross Network (DCN)** và **Context-Gated Conditioning (FiLM)**.

```
Input Features (X_it) ──────┐
                            ▼
Input Context (Z_t) ───► [FiLM Gate] ──► [Modulated Factors] 
                                                │
                 ┌──────────────────────────────┴──────────────────────────────┐
                 ▼                                                             ▼
     [Explicit Cross Network]                                       [Deep Non-linear MLP]
  (Học tương tác bậc x_0 * x_l)                                  (Học quan hệ phi tuyến sâu)
                 │                                                             │
                 └──────────────────────────────┬──────────────────────────────┘
                                                ▼
                                         [Concatenation]
                                                ▼
                                    [Cross-Sectional Softmax / IC Head]
                                                ▼
                                    Predicted Alpha Score \hat{r}
```

* **Ưu điểm vượt trội:**
  1. *Explicit Cross Layer:* Tạo ra các tương tác đặc trưng bậc $1, 2, 3...$ một cách tường minh, dễ dàng trích xuất trọng số ma trận để biết factor nào kết hợp với factor nào.
  2. *FiLM Modulation:* Cho phép ngữ cảnh thị trường $Z_t$ "bật/tắt" hoặc khuếch đại/triệt tiêu các tín hiệu alpha cụ thể mà không làm nổ số lượng tham số.

---

## 4. Bẫy Kỹ Thuật Định Lượng & Giải Pháp Kiểm Soát

> [!CAUTION]
> Trong Machine Learning ứng dụng vào Quantitative Finance, 90% các kết quả "thần thánh" (Sharpe > 3.0, Accuracy > 75%) đều đến từ lỗi thiết kế dữ liệu. Dự án cần thiết lập các chốt chặn nghiêm ngặt ngay từ đầu.

### 4.1. Data Leakage (Rò rỉ tương lai)
* **Bẫy:** Sử dụng các chỉ báo có nhìn trước (như trung bình động hai chiều, lọc HP-filter, tính chuẩn hóa $Z$-score trên toàn bộ chu kỳ dữ liệu lịch sử bao gồm cả test set).
* **Giải pháp:** Áp dụng nguyên tắc **Point-in-Time strictly**: Mọi phép chuẩn hóa (StandardScaler, MinMax, QuantileTransform) chỉ được tính trên cross-section tại đúng ngày $t$ hoặc fit trên cửa sổ quá khứ $t-W \dots t$.

### 4.2. Nhãn có Horizon dài đè lên nhau (Overlapping Labels)
* **Bẫy:** Dự đoán forward return 5 ngày hoặc 20 ngày ($r_{t \to t+5}$). Các điểm dữ liệu ngày $t, t+1, t+2$ chia sẻ chung thông tin thị trường của các ngày tiếp theo. Nếu chia k-fold hoặc train/test thông thường, mô hình sẽ nhớ thông tin tương lai.
* **Giải pháp:** Triển khai **Purged & Embargoed Cross-Validation**:
  * Khi lấy tập Test, loại bỏ toàn bộ các sample trong tập Train có nhãn vắt qua tập Test (Purging).
  * Tạo khoảng đệm (Embargo) từ 5–10 ngày sau tập Test trước khi cho Train lại để tránh autocorrelation rò rỉ.

```
Train Fold: [Day 1 ................. Day 100]
Purge Gap:                                  [101..105] (Xóa bỏ vì vắt nhãn)
Test Fold:                                            [106 ....... Day 130]
Embargo:                                                                   [131..135] (Đệm)
Next Train Fold:                                                                       [136 ...]
```

### 4.3. Lỗi chọn hàm Loss sai bản chất tài chính
* **Bẫy:** Dùng MSE/MAE để train dự đoán biến động tỷ suất sinh lợi. Một cổ phiếu có return biến động từ $0.001 \to 0.005$ sẽ bị MSE coi nhẹ hơn một outlier biến động từ $0.05 \to 0.10$, dẫn đến mô hình cố fit các cổ phiếu rác biến động mạnh.
* **Giải pháp:** Tối ưu hóa mục tiêu theo **Spearman Rank Correlation** hoặc **Differentiable Pearson Loss**:

```math
\mathcal{L}_{\text{IC}} = - \frac{\sum (\hat{y} - \bar{\hat{y}})(y - \bar{y})}{\sqrt{\sum (\hat{y} - \bar{\hat{y}})^2 \sum (y - \bar{y})^2}}
```

### 4.4. Chi phí giao dịch & Thanh khoản ảo (Slippage & Transaction Costs)
* **Bẫy:** Mô hình cho tín hiệu mua bán liên tục mỗi ngày (Turnover 80%/ngày), tạo ra đường cong PnL dốc đứng nếu không trừ phí, nhưng âm vốn hoàn toàn khi áp phí sàn và trượt giá.
* **Giải pháp:**
  * Giả định phí và trượt giá bảo thủ: Tối thiểu 5–10 bps/chiều đối với Large-cap US Equities/ETFs, và 15–25 bps đối với Mid-cap / VN Equities.
  * Thêm thành phần phạt turnover vào loss function hoặc lọc tần suất tái cân bằng (ví dụ: weekly/bi-weekly rebalancing).

---

## 5. Cấu Trúc Repository Đề Xuất

```text
neuralfactor/
├── configs/
│   ├── dataset.yaml            # Danh sách Universe (ETFs/Equities), time range
│   ├── factors.yaml            # Danh sách các formula factor (Momentum, Vol, Quality)
│   ├── model.yaml              # Hyperparameters của DCN-FiLM
│   └── backtest.yaml           # Phí giao dịch, rebalance frequency, capital
│
├── data/
│   ├── raw/                    # Dữ liệu OHLCV thô (Parquet format)
│   ├── processed/              # Factor tables đã căn chuẩn Point-in-time
│   └── context/                # Dữ liệu Regime & Macro (VIX, Yield curve)
│
├── notebooks/
│   ├── 01_eda_factor_distribution.ipynb
│   ├── 02_factor_interaction_discovery.ipynb
│   ├── 03_conditional_regime_analysis.ipynb
│   └── 04_backtest_attribution.ipynb
│
├── src/neuralfactor/
│   ├── data/
│   │   ├── downloader.py       # Tải dữ liệu từ Yahoo Finance / Polygon / TCBS
│   │   ├── splitter.py         # Purged & Embargoed walk-forward split
│   │   └── dataset.py          # PyTorch CrossSectionalDataset & DataLoader
│   │
│   ├── factors/
│   │   ├── technical.py        # Momentum, Reversal, RSI, Realized Volatility
│   │   ├── liquidity.py        # Amihud, Roll spread, Turnover ratio
│   │   └── context.py          # Market indicators (VIX, Trend, Breadth)
│   │
│   ├── models/
│   │   ├── dcn.py              # Explicit Cross Layers
│   │   ├── film.py             # Feature-wise Linear Modulation
│   │   ├── neural_factor.py    # Kiến trúc tích hợp hoàn chỉnh
│   │   └── losses.py           # Differentiable IC loss, Pairwise loss
│   │
│   ├── engine/
│   │   ├── discovery.py        # Trích xuất trọng số tương tác nhân tố
│   │   ├── ranking.py          # Cross-sectional stock ranker
│   │   └── attribution.py      # Feature attribution & Shapley values
│   │
│   └── backtest/
│       ├── portfolio.py        # Quantile / Markowitz weight allocation
│       └── metrics.py          # Sharpe, IC, Rank IC, Drawdown, Turnover
│
├── tests/                      # Unit tests cho data alignment & leakage prevention
├── train.py                    # Script chạy huấn luyện mô hình
├── evaluate.py                 # Đánh giá OOS IC & Factor discovery
└── backtest.py                 # Thực thi mô phỏng danh mục thực tế
```

---

## 6. Lộ Trình Triển Khai 6 Tuần (Roadmap)

```mermaid
flowchart LR
    W1["Tuần 1: Data & Leakage-Free Pipeline"] --> W2["Tuần 2: PyTorch Dataset & DCN Baseline"]
    W2 --> W3["Tuần 3: FiLM Context Gating"]
    W3 --> W4["Tuần 4: IC Metrics & Discovery"]
    W4 --> W5["Tuần 5: Vectorized Backtest"]
    W5 --> W6["Tuần 6: Ablation Study & Report"]
```

* **Tuần 1: Data Engine & Point-in-Time Pipeline**
  * Tải và làm sạch dữ liệu cho Universe mục tiêu (Khuyến nghị: Rổ ETF thanh khoản cao hoặc S&P 500).
  * Xây dựng engine tính toán 20 factor kinh điển (Momentum 1M/3M/12M, Volatility 21D, Amihud Illiquidity, Drawdown...).
  * Xây dựng bộ chia `PurgedGroupTimeSeriesSplit` chống leakage.
* **Tuần 2: Khung PyTorch & Baseline MLP / Explicit Cross**
  * Viết custom `Dataset` trả về tensor $X_t$ (factors) và $y_t$ (forward return).
  * Huấn luyện mô hình Linear Regression và MLP đơn giản để làm benchmark.
  * Tích hợp Differentiable IC Loss.
* **Tuần 3: Module B — Conditional Context Gating (FiLM)**
  * Tích hợp vector bối cảnh thị trường $Z_t$.
  * Lắp ráp cơ chế FiLM Layer để điều biến trọng số factor theo biến động thị trường.
* **Tuần 4: Module A & C — Factor Discovery & Ranking Engine**
  * Trích xuất ma trận tương tác từ Cross Layers để tìm cặp factor hiệu quả.
  * Tính toán chuỗi Information Coefficient ($IC$) và Rank IC out-of-sample qua các năm.
* **Tuần 5: Module D — Vectorized Backtest Engine**
  * Xây dựng danh mục Top-Quantile Long/Short.
  * Đưa chi phí trượt giá và phí giao dịch thực tế vào.
  * Xuất biểu đồ PnL, Drawdown, Sharpe ratio và bảng thống kê Turnover.
* **Tuần 6: Ablation Study & Đóng gói Báo cáo Nghiên cứu**
  * Thử nghiệm bóc tách: *Linear vs MLP vs DCN vs DCN+FiLM*. Chứng minh giá trị thực sự của phần Deep Learning so với Linear model.
  * Hoàn thiện Research Paper / Documentation repository.
