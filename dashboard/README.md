# Dashboard: PhoBERT + Chuẩn hóa Teencode

Dashboard trực quan hóa dữ liệu, module chuẩn hóa teencode, kết quả đánh giá 3 seed và dự đoán sắc thái bình luận tiếng Việt trực tiếp.

## Cài đặt & Chạy

Chạy từ **thư mục gốc** của repo:

```bash
pip install "streamlit>=1.50" plotly pandas scikit-learn pyvi
streamlit run dashboard/app.py
```

## Sử dụng trang "Dự đoán trực tiếp"

1. Cài thêm thư viện suy luận:
   ```bash
   pip install torch transformers
   ```
2. Tải thư mục checkpoint `proposed_model_seed42` và `baseline_model_seed42` vào thư mục `checkpoints/` ở gốc repo (hoặc nhập đường dẫn trực tiếp ở thanh bên trái / qua biến môi trường `PHOBERT_PROPOSED`, `PHOBERT_BASELINE`).
