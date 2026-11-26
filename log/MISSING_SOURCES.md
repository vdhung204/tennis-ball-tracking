# Nguồn Drive chưa xác minh

Cập nhật ngày 26/11/2026.

- `MyDrive/tennis_cv_experiments_v2/`
- `MyDrive/tennis_cv_experiments_v3/`

Hai thư mục không xuất hiện qua tìm kiếm hoặc danh sách My Drive gốc của kết nối đã dùng. Chưa xác nhận toàn bộ log/job chỉ có ở đó đã nằm trong các bản sao hiện có. Cần liên kết/ID truy cập được hoặc kết nối Drive chứa chúng để đối chiếu tiếp; không kết luận rằng chúng đã bị xóa.

Đã khôi phục CNN baseline đúng hash, history đủ 8 epoch của `cnn_run_01/last.pt`, và tải file ngoài trọng số của bốn run trong `datasets/tennis_dataset/`. Sau yêu cầu tinh gọn, repo giữ bằng chứng cần cho báo cáo trong `log/baselines/`, `log/phase3/`, `log/checkpoint_metadata/`; bản sao trùng, trạng thái truyền file và dữ liệu dẫn xuất đã được bỏ.

Nguồn và checksum của những file còn giữ nằm ở [artifact_import_manifest.json](artifact_import_manifest.json). `checkpoints/manifest.json` không còn checkpoint thiếu trong ma trận chung.
