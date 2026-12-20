# RiverBank AI | Phát hiện xói lở và bồi tụ trên sông Tiền

Trong [nhóm nghiên cứu](docs/contributions.md), tôi phụ trách xây dựng bộ dữ liệu Sentinel-2 trên hành lang sông rộng **528 km²** và huấn luyện sáu mô hình bằng PyTorch và Open-CD. Từ hai ảnh cách nhau một năm, mô hình phân loại từng điểm ảnh thành ổn định, xói lở hoặc bồi tụ.

**SNUNet-CD dẫn đầu cả ba chỉ số** trên 268 cặp ảnh kiểm thử. F1 phát hiện biến động đạt **79,31%**, cao hơn FC-Siam-Diff 9,71 điểm phần trăm. F1 xói lở đạt 81,83% và F1 bồi tụ đạt 67,43%.

[English](README.md) · [Phân tích kết quả](results/README.md) · [Hướng dẫn chạy](docs/reproducibility.md)

![So sánh F1 phát hiện biến động, xói lở và bồi tụ của sáu mô hình trên tập V3](results/figures/v3_test_f1.svg)

Chỉ [2,45% số điểm ảnh hợp lệ](03_DATA_PROTOCOL/EXPECTED_DATASET_PROTOCOL.json) có nhãn biến động. Nếu luôn dự đoán “ổn định”, mô hình vẫn phân loại đúng 97,55% số điểm ảnh dù bỏ sót toàn bộ vùng thay đổi.

F1 phát hiện biến động vẫn tính đúng khi mô hình nhầm bồi tụ thành xói lở. FC-Siam-Diff đứng thứ hai về phát hiện biến động nhưng đứng cuối về nhận diện bồi tụ (17,56%).

## Tôi xây dựng dữ liệu như thế nào?

Tôi dùng Google Earth Engine, QGIS và Python để đưa các ảnh mùa khô về cùng lưới 10 m. Từ chỉ số nước MNDWI và ngưỡng Otsu, tôi xác định mặt nước từng năm, rồi gán nhãn **đất → nước** là xói lở và **nước → đất** là bồi tụ. Các chỉ số đo mức độ khớp với nhãn suy ra từ ảnh vệ tinh. Nghiên cứu chưa có đối chứng thực địa độc lập.

| Ảnh tổng hợp mùa khô, 2018–2026 | Sáu kênh phổ Sentinel-2 năm 2026 |
|:---:|:---:|
| <img src="results/data/Figure_4_1_annual_sentinel2_composites.png" width="330" alt="Ảnh năm 2018 thiếu dữ liệu ở một phần hành lang sông."> | <img src="results/data/Figure_4_2_sentinel2_six_bands_2026.png" width="560" alt="Sáu kênh phổ của cùng khu vực năm 2026."> |

Ảnh năm 2018 chỉ có **53,26% điểm ảnh hợp lệ**, trong khi mỗi năm sau đó đều đạt trên 99%. Tôi loại cặp 2018–2019 và giữ năm kênh phổ cho mỗi thời điểm, gồm lục, đỏ, cận hồng ngoại và hai kênh hồng ngoại sóng ngắn.

| Tập V3 | Giai đoạn | Số cặp ảnh 256 × 256 có sẵn |
|---|---|---:|
| Huấn luyện | 2019–2021 | 1.050 |
| Kiểm định | 2022–2023 | 134 |
| Kiểm thử | 2024–2026 | 268 |

Tôi chỉ dùng [dữ liệu huấn luyện](data_pipeline/README.md) để tạo mặt nạ vùng ven bờ và tính các tham số chuẩn hóa. Các tập tách biệt theo năm, nhưng có thể trùng đoạn sông.

<details>
<summary>Kiểm tra nhãn, hàm mất mát và quá trình huấn luyện</summary>

Hai người gán nhãn độc lập thống nhất ở 137/166 mẫu, đạt 82,5% với Cohen’s κ = 0,706. Mỗi mẫu ứng với một bên bờ của một đoạn sông trong một giai đoạn. Đây là phép kiểm tra riêng về độ nhất quán giữa hai người gán nhãn.

Tôi kết hợp [ba thành phần](docs/architecture.md) trong hàm mất mát gồm focal loss (35%), Tversky loss cho vùng biến động (40%) và cross-entropy phân biệt xói lở với bồi tụ (25%). Khi đảo thứ tự hai ảnh để tăng cường dữ liệu, tôi cũng đảo nhãn xói lở và bồi tụ.

![Điểm kiểm định của sáu mô hình qua 100 epoch](results/figures/06_validation_curves.png)

Tôi huấn luyện mỗi mô hình 100 epoch trên GPU T4 của Kaggle với seed 42. Điểm chọn checkpoint là trung bình của F1 phát hiện biến động và trung bình điều hòa giữa F1 xói lở với F1 bồi tụ. SNUNet-CD đạt điểm kiểm định cao nhất ở epoch 47.

[Mã tạo dữ liệu](01_FINAL_SOURCE/tools/build_opencd_dataset.py) · [Cấu hình mô hình](01_FINAL_SOURCE/overlay/projects/vmd_riverbank/configs/v3/) · [Thiết kế thực nghiệm](01_FINAL_SOURCE/RESEARCH_PROTOCOL.md)

</details>

## Vì sao cần xem riêng từng giai đoạn?

![Mức chênh lệch F1 giữa hai kỳ kiểm thử. Cả sáu mô hình đều tăng F1 phát hiện biến động và giảm F1 bồi tụ.](results/figures/v3_period_deltas.svg)

Từ [2024–2025 sang 2025–2026](results/tables/benchmark_by_period.csv), **cả sáu mô hình đều phát hiện biến động tốt hơn nhưng nhận diện bồi tụ kém hơn**. Với SNUNet-CD, F1 phát hiện biến động tăng từ 67,83% lên 83,47%, còn F1 bồi tụ giảm từ 72,87% xuống 55,06%.

## Huấn luyện lại SNUNet-CD

![Kết quả của hai checkpoint trên cùng tập Refined](results/refined/notebook_figures/cell_30_output_02.png)

Trên cùng [248 cặp ảnh Refined](experiments/refined_dataset/README.md), F1 phát hiện biến động tăng từ **77,26% lên 78,38%** sau khi huấn luyện lại. Mức tăng 1,12 điểm phần trăm được tính trên tập này. Kết quả 79,31% ở đầu trang thuộc tập V3 gồm 268 cặp ảnh.

### Mô hình bỏ sót gì?

<p align="center">
  <img src="results/refined/Figure_4_10_snunet_refined_qualitative_predictions.png" width="560" alt="Sáu mẫu kiểm thử của SNUNet-CD Refined ở epoch 84. Mô hình bỏ sót một số vùng bồi tụ ở hàng 4.">
</p>

*Hai cột đầu là ảnh màu giả của hai năm. Cột ba là nhãn tham chiếu suy ra từ vệ tinh, cột cuối là dự đoán. Trên hai cột mặt nạ, màu đỏ chỉ xói lở, xanh dương chỉ bồi tụ, xám là vùng ổn định và trắng là vùng loại khỏi đánh giá.*

Ở **hàng 2**, mô hình bám được dải xói lở hẹp dọc khúc cong. Ở **hàng 4**, một số cụm bồi tụ nhỏ màu xanh gần giữa ảnh tham chiếu biến mất trên bản đồ dự đoán.

## Thử nghiệm SNUNet V5

Tôi bổ sung chỉ số phổ, cơ chế kết hợp đặc trưng ở nhiều tỉ lệ và thông tin đường biên vào [SNUNet V5](experiments/snunet_v5/README.md). Với 134 cặp ảnh trùng mã ở giai đoạn 2025–2026, F1 bồi tụ của V5 cao hơn V3 **5,99 điểm phần trăm** (61,05% so với 55,06%), còn F1 phát hiện biến động thấp hơn 0,59 điểm. V3 vẫn dẫn trước về [điểm tổng hợp trên cả hai giai đoạn](results/README.md#did-v5-improve-deposition). [Mặt nạ vùng ven bờ](docs/dataset.md) của hai lần chạy khác nhau nên chưa thể tách riêng ảnh hưởng của kiến trúc.

[Ứng dụng xem kết quả](demo/README.md) dùng các hình và bảng đã lưu. Để chạy suy luận cần có dữ liệu đầu vào và [trọng số](05_RELEASES/README.md) tương ứng.

[Mã nguồn](01_FINAL_SOURCE/overlay/riverbank_opencd/) · [Kiểm thử](docs/verification_status.md) · [Giới hạn nghiên cứu](docs/limitations.md)
