# RiverBank AI | Phát hiện biến động bờ sông từ ảnh Sentinel-2

Mô hình so sánh ảnh vệ tinh của hai năm liên tiếp để xác định từng điểm ảnh ổn định, bị xói lở hay có bồi tụ. Nhãn xói lở tương ứng với chuyển đổi từ đất sang nước. Nhãn bồi tụ thể hiện chiều ngược lại.

Trong nhóm nghiên cứu, tôi phụ trách chuẩn bị và kiểm tra dữ liệu ảnh, điều chỉnh sáu mô hình học sâu cho đầu vào đa phổ, huấn luyện và đánh giá trên Kaggle. Tôi cũng phát triển và thử nghiệm biến thể SNUNet V5.

## Kết quả chính

Trên 268 ô ảnh kiểm thử, **SNUNet-CD** dẫn đầu sáu mô hình với F1 phát hiện biến động đạt **79,31%**. F1 xói lở đạt 81,83% và F1 bồi tụ đạt 67,43%. Các chỉ số đo mức độ khớp với nhãn suy ra từ ảnh vệ tinh. Nghiên cứu chưa có đối chứng thực địa độc lập.

Từ giai đoạn 2024–2025 sang 2025–2026, cả sáu mô hình đều đạt F1 phát hiện biến động cao hơn nhưng F1 bồi tụ thấp hơn. Vì vậy, chỉ nhìn vào F1 phát hiện biến động có thể bỏ sót điểm yếu khi phân biệt hai hướng thay đổi.

## Hai thử nghiệm tiếp theo

- Trên cùng 248 ô ảnh kiểm thử của [bộ Refined](experiments/refined_dataset/README.md), F1 phát hiện biến động tăng từ 77,26% lên 78,38% sau khi huấn luyện lại.
- Trong giai đoạn 2025–2026, [SNUNet V5](experiments/snunet_v5/README.md) đạt F1 bồi tụ 61,05% so với 55,06% của V3, trong khi F1 phát hiện biến động giảm nhẹ. Mặt nạ vùng ven bờ khác nhau nên chưa thể tách riêng tác động của kiến trúc.

Mô hình nhận diện thay đổi giữa hai thời điểm đã quan sát. Để dự báo xói lở tương lai cần một thiết kế đánh giá riêng.

[Ảnh dự đoán](results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png) · [Bảng kết quả](results/README.md) · [Dữ liệu](docs/dataset.md) · [Mã nguồn](01_FINAL_SOURCE/overlay/riverbank_opencd/) · [Hướng dẫn chạy](docs/reproducibility.md) · [English](README.md)
