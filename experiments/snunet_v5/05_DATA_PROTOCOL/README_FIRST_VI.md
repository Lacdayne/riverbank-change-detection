# RIVERBANK OPEN-CD V3 - GÓI TÁI LẬP THÍ NGHIỆM

Gói này không chỉ chứa kết quả. Nó lưu **mã gốc**, **các bản sửa cuối**, **cấu hình chính thức**, **sáu checkpoint**, **split chuẩn**, **môi trường khóa phiên bản** và **notebook chạy lại trên Kaggle**.

## Hai chế độ tái lập

1. **Kiểm chứng kết quả đã báo cáo:** cài môi trường, dựng đúng dataset canonical, rồi test sáu checkpoint trong `05_RELEASES`. Đây là cách tái tạo gần như đúng các chỉ số chính thức.
2. **Huấn luyện lại từ đầu:** chạy `04_RUN/train_all.sh`. Do cấu hình đã dùng `deterministic=False`, điểm số có thể lệch nhẹ giữa các lần chạy GPU dù giao thức giống nhau.

## Input bắt buộc

Kaggle Notebook phải Add Input bộ dữ liệu gồm:

- `annual_composites_2019_2026`: tám ảnh năm 2019-2026, mỗi ảnh 6 band theo thứ tự Blue, Green, Red, NIR, SWIR1, SWIR2;
- `pseudo_labels_2019_2026`: nhãn cặp năm 2019-2020 đến 2025-2026;
- bundle này.

Dữ liệu gốc không bị sửa. Script chỉ tạo symlink/copy chuẩn hóa tên file trong `/kaggle/working`, sau đó tạo dataset phái sinh.

## Trình tự chuẩn trên Kaggle

```bash
# 1. Settings: GPU T4, Internet On
bash 02_ENVIRONMENT/setup_kaggle_exact.sh

# 2. Dựng dataset và kiểm tra khớp split canonical
/kaggle/working/miniforge3/envs/opencd310/bin/python   03_DATA_PROTOCOL/prepare_dataset_strict.py

# 3. Kiểm tra nhanh cấu trúc
/kaggle/working/miniforge3/envs/opencd310/bin/python   03_DATA_PROTOCOL/verify_canonical_dataset.py

# 4. Smoke test một epoch
bash 04_RUN/smoke_test.sh

# 5A. Kiểm chứng checkpoint chính thức
/kaggle/working/miniforge3/envs/opencd310/bin/python   04_RUN/test_official_checkpoints.py --periods overall 2024_2025 2025_2026

# 5B. Hoặc huấn luyện lại sáu mô hình
bash 04_RUN/train_all.sh
```

## Dấu hiệu dataset đúng bản benchmark

- bank zone: 3,931,686 pixel;
- train: 1,050 patch;
- validation: 134 patch;
- test: 268 patch;
- `train_v3_balanced.txt`: 1,600 dòng.

Nếu script báo `CANONICAL_MISMATCH`, không được dùng tập dựng lại đó để tuyên bố tái tạo chính xác bảng metric. Có thể dùng `--allow-variant` chỉ cho phân tích định tính.

## Môi trường chính thức

- Python 3.10.20;
- PyTorch 2.1.2+cu118;
- CUDA build 11.8;
- GPU dùng trong thí nghiệm: NVIDIA Tesla T4, một GPU;
- Open-CD v1.1.0;
- MMCV 2.1.0, MMEngine 0.10.1, MMSegmentation 1.2.2, MMDetection 3.2.0, MMPretrain 1.1.1;
- NumPy 1.26.4, SciPy 1.12.0, Rasterio 1.3.11, OpenCV 4.10.0.84.

Đọc `07_DOCS/HUONG_DAN_TAI_LAP_VI.md` để biết chi tiết.
