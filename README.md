# PhoBERT kết hợp module chuẩn hóa Teencode trong phân loại sắc thái bình luận tiếng Việt

Đề tài học phần Học máy nâng cao, lớp D18CNPM3, Trường Đại học Điện lực.
Thành viên: Dương Tiến Chiến, Nguyễn Hữu Hiếu, Lê Văn Sơn. Giảng viên hướng dẫn: TS. Vũ Văn Định.

Bình luận tiếng Việt trên mạng chứa nhiều teencode (viết tắt, biến âm, kéo dài ký tự, bỏ dấu, emoji). PhoBERT được
huấn luyện trên văn bản chuẩn nên tách các từ này thành nhiều mảnh subword vô nghĩa. Đề tài đặt một module chuẩn
hóa teencode trước PhoBERT và so sánh hai mô hình trong cùng điều kiện:

- **Baseline:** PhoBERT trên văn bản gốc (cột `text_raw_segmented`).
- **Đề xuất:** PhoBERT trên văn bản đã qua module chuẩn hóa (cột `text_normalized_segmented`).

Nhãn: `0` Tiêu cực, `1` Trung tính, `2` Tích cực.

## Dữ liệu (thư mục `data/v2`)

Dữ liệu gốc `vne_dataset.csv` có 4.896 bình luận. Sau khi bỏ câu rỗng, câu tiếng Anh thuần, câu trùng và sửa nhãn
(xem `data/v2/cleaning_report.json`, `data/manual_label_fixes.csv`) còn 4.478 câu, chia phân tầng 80/10/10 với seed 42.

| Tệp | Số câu | Dùng để |
|---|---:|---|
| `train.csv` | 3.582 | Tập huấn luyện gốc |
| `train_aug.csv` | 10.099 | Tập huấn luyện đã tăng cường teencode tổng hợp và bỏ dấu (dùng để train) |
| `val.csv` | 448 | Chọn checkpoint |
| `test.csv` | 448 | Đánh giá chính |
| `test_teencode.csv` | 56 | Các câu test có teencode thật |
| `test_noise_10/30/50.csv` | 448 | Test chèn 10%, 30%, 50% teencode tổng hợp |
| `test_khong_dau.csv` | 448 | Test đã bỏ dấu (kiểm tra giới hạn của module) |

Các tệp `train.csv`, `val.csv`, `test.csv`, `test_teencode.csv` ở thư mục gốc là **dữ liệu phiên bản 1**, chỉ giữ lại
để đối chiếu; mọi kết quả trong báo cáo dùng `data/v2`.

## Kết quả chính (trung bình 3 seed 42, 123, 456)

| Tập kiểm tra | Baseline Macro F1 | Đề xuất Macro F1 |
|---|---:|---:|
| test (448) | 85,08 ± 0,85 | 85,46 ± 0,51 |
| test_teencode (56) | 87,03 ± 2,82 | 89,51 ± 6,39 |
| noise_10 | 84,69 ± 0,77 | 85,29 ± 0,43 |
| noise_30 | 84,34 ± 0,71 | 85,55 ± 0,42 |
| noise_50 | 83,01 ± 0,29 | 84,33 ± 0,53 |
| không dấu | 65,96 ± 1,53 | 67,13 ± 1,46 |

- Trên các câu có teencode, module giảm tỷ lệ từ bị PhoBERT tách thành nhiều subword từ 20,09% xuống 12,42% (giảm 38,2%).
- Mô hình Đề xuất tốt hơn ở mọi tập, khoảng cách tăng khi nhiễu teencode tăng; tuy nhiên kiểm định McNemar trên tập test
  chưa cho thấy khác biệt có ý nghĩa thống kê (p > 0,05).
- Module chưa khôi phục được câu bỏ dấu: cả hai mô hình đều giảm mạnh trên tập không dấu.
- Class weight (`train_class_weight.py`) giúp Baseline tăng F1 lớp Trung tính trên test (77,20 → 78,36), các trường hợp còn lại thay đổi không đáng kể.

## Cấu trúc mã nguồn

| Tệp / thư mục | Nội dung |
|---|---|
| `preprocess_v2.py` | Làm sạch, chia tập, tăng cường dữ liệu, sinh các tập test nhiễu |
| `teencode_normalizer.py` | Module chuẩn hóa teencode (v2) |
| `teencode_generator.py` | Sinh teencode tổng hợp để tăng cường và tạo tập nhiễu |
| `teencode_dict.json` | Từ điển teencode (362 mục) |
| `train_model_extended.py` | Huấn luyện Baseline và Đề xuất trên 3 seed, xuất dự đoán vào `model_outputs/` |
| `train_class_weight.py` | Thí nghiệm class weight, xuất vào `model_outputs/class_weight/` |
| `evaluation/` | Tính độ đo, kiểm định McNemar, phân tích lỗi |
| `viz/` | Biểu đồ khám phá dữ liệu, độ phân mảnh, t-SNE/UMAP |
| `dashboard/app.py` | Dashboard Streamlit tổng hợp kết quả |
| `tests/` | Kiểm thử module chuẩn hóa |
| `preprocess.py`, `train_model.py` | Phiên bản 1, giữ lại để đối chiếu |

## Cách chạy

```bash
pip install -r requirements.txt

python preprocess_v2.py                 # tạo data/v2
python train_model_extended.py          # huấn luyện 2 mô hình x 3 seed (nên chạy trên GPU, ví dụ Colab)
python train_class_weight.py            # thí nghiệm class weight (tuỳ chọn)
python evaluation/run_all.py            # độ đo, kiểm định, phân tích lỗi
python viz/run_eda.py                   # biểu đồ khám phá dữ liệu
streamlit run dashboard/app.py          # mở dashboard
pytest -q tests                         # kiểm thử module chuẩn hóa
```

Kết quả dự đoán của cả 3 seed đã có sẵn trong `model_outputs/`, nên có thể chạy phần đánh giá và dashboard mà không cần huấn luyện lại.
