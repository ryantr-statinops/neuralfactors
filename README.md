# NeuralFactor: Nonlinear Financial Factor Interaction & Conditional Intelligence Engine

NeuralFactor là một Quantitative Deep Learning Research Framework được xây dựng trên PyTorch, tập trung vào việc mô hình hóa các tương tác phi tuyến (Nonlinear Factor Interactions) và tính thích nghi theo chế độ thị trường (Conditional Market Regimes).

## 📖 Chi tiết Proposal & Technical Specification
Xem toàn bộ đặc tả thiết kế, 4 module độc lập, kiến trúc mô hình và các bẫy kỹ thuật tại:
👉 [docs/neuralfactor_proposal.md](docs/neuralfactor_proposal.md)

## 📌 Các Module Cốt Lõi
- **Module A: Factor Interaction Discovery:** Khám phá tương tác bậc cao giữa các factor tài chính bằng Deep & Cross Network (DCN).
- **Module B: Conditional Factor Intelligence:** Điều biến độ nhạy factor theo ngữ cảnh vĩ mô / chế độ thị trường bằng FiLM (Feature-wise Linear Modulation).
- **Module C: Neural Cross-Sectional Ranking:** Xếp hạng tài sản theo Alpha score bằng hàm Loss tối ưu trực tiếp cho Information Coefficient (Spearman Rank Loss).
- **Module D: Neural Factor Portfolio Engine:** Tối ưu hóa phân bổ tỷ trọng danh mục có kiểm soát chi phí giao dịch và turnover.
