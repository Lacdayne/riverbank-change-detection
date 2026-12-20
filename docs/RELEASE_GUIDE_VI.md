# RiverBank AI — Hướng dẫn công bố Portfolio

## 1. Chọn đúng file

| Gói | Cách sử dụng |
|---|---|
| RiverBank_AI_GitHub_Portfolio_FINAL.zip | Gói duy nhất cần upload source lên GitHub. Giải nén trước. |
| RiverBank_AI_Optional_Models_V3_Refined.zip | Tùy chọn: sáu archive V3, archive Refined, tài nguyên model card và ba cặp mẫu để lưu/chạy thử. Không commit lên GitHub. |
| RiverBank_AI_Optional_Model_V5.zip | Tùy chọn: archive V5 nguyên bản. Không commit lên GitHub. |

Các bản đồ án, báo cáo và private reference cũ chỉ dùng lưu trữ. Không tải lại dataset vài GB hoặc nghiệm thu GPU nếu mục tiêu là giới thiệu nghiên cứu đã hoàn thành.

## 2. Upload GitHub (Windows, GitHub Desktop)

1. Giải nén gói Source. Đặt thư mục `riverbank-change-detection` vào nơi lưu project. Khi mở thư mục phải nhìn thấy ngay `README.md`, `01_FINAL_SOURCE`, `results` và `experiments`.
2. Cài và đăng nhập GitHub Desktop (https://desktop.github.com/).
3. Chọn File > Add local repository, chọn thư mục vừa giải nén. Nếu thư mục chưa là Git repository, chọn tạo repository tại chính thư mục đó; kiểm tra để không tạo thêm một thư mục lồng.
4. Kiểm tra danh sách file, commit với message `Initial research portfolio release`. Chọn Publish repository, đặt tên `riverbank-change-detection`, giữ Private lúc đầu.
5. Trên GitHub, kiểm tra README được render, ảnh dự đoán và biểu đồ hiển thị, các đường dẫn mở đúng. Xác nhận đồng tác giả, quyền công bố source và hình ảnh, điều khoản bên thứ ba và license. Không tự gán giấy phép khi chưa được phép.
6. Nếu đã xác nhận, vào Settings > General > Danger Zone > Change repository visibility, chuyển Public.
7. Mở URL ở trình duyệt ẩn danh để kiểm tra. Ghim repo trên hồ sơ GitHub và dán URL vào CV.

Mô tả repo đề xuất: `Multispectral Sentinel-2 riverbank change detection with six deep learning architectures, data refinement, and an advanced SNUNet model.`

Topics đề xuất: `deep-learning`, `computer-vision`, `change-detection`, `remote-sensing`, `sentinel-2`, `pytorch`, `geospatial`, `semantic-segmentation`.

## 3. Không đưa những thứ này vào source GitHub

Không upload dataset Original/Refined toàn bộ, file `.pth`, archive model, bản báo cáo đầy đủ chứa thông tin cá nhân, private reference, API key, token hoặc thư mục môi trường. Giữ nguyên source và config bên trong gói đã chuẩn hóa.

Nếu có quyền phân phối checkpoint, GitHub Releases là lựa chọn tùy chọn: tạo tag và đính kèm từng ZIP model gốc trong `GitHub_Releases/`. Không nén lại hoặc thay tên ZIP bên trong. Kiểm tra hash theo `05_RELEASES/all_assets_sha256.json`. Có thể chỉ công bố checkpoint SNUNet epoch 47 nếu muốn gọn. Không bắt buộc.

## 4. Kaggle, Hugging Face, demo — tùy chọn

Giữ dữ liệu trên Kaggle Private nếu cần. Không yêu cầu nghiệm thu Kaggle, chạy lại 600 epoch hoặc tạo prediction mới để đưa project vào CV. Ảnh dự đoán Refined thật và kết quả đã lưu có ngay trong README. Nếu muốn chạy lại sau này, xem `docs/reproducibility.md`. Demo tĩnh chỉ hiển thị kết quả; demo inference cần kiểm thử trước khi tuyên bố hoạt động.

## 5. CV

Dùng bản tiếng Anh tại `docs/cv_entry.md`, điều chỉnh động từ theo đúng phần bạn trực tiếp làm. Nêu F1-change 79.31% và F1-erosion 81.83% trên 268 test patches có pseudo-label của benchmark gốc. Không nhận công việc Classical ML. Chỉ ghi URL demo khi thật sự có demo hoạt động.

## 6. Phạm vi nghiệm thu

Bộ source là research portfolio với kết quả đã báo cáo, không phải sản phẩm production. 15/15 raster gốc khớp manifest; 44 file cốt lõi được bảo toàn; 8 archive model gốc giữ nguyên bytes. Audit bank-zone được giữ trong tài liệu kỹ thuật. Báo cáo có mô tả loại ảnh 2018, thay đổi logic mặt nạ và các tập kiểm thử khác nhau; không xác lập nguyên nhân chính xác cho chênh lệch 86.014 pixel. Không sửa kết quả lịch sử để ép khớp. Không có kết quả GPU mới; chưa công bố trực tuyến và vẫn cần xác nhận quyền chia sẻ.
