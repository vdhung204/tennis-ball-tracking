# Bằng chứng dùng cho báo cáo

Các kết quả chung nằm trong `phase3/`; log giai đoạn ban đầu nằm trong `baselines/`. Repo giữ dữ liệu cần kiểm chứng thí nghiệm, gồm cả kết quả không cải thiện và checkpoint không thuộc top 3.

| Vị trí | Nội dung |
|---|---|
| [phase3/summary.json](phase3/summary.json), [comparison.csv](phase3/comparison.csv) | So sánh baseline và mô hình được chọn |
| [phase3/frozen_selection.json](phase3/frozen_selection.json) | Checkpoint và tracking chọn trên validation trước khi test |
| `phase3/reports/` | Ma trận checkpoint, metrics, quét tham số và dự đoán validation/test |
| `phase3/training_history/` | History, config và log huấn luyện chung |
| `baselines/cnn_run_01/` | CNN ban đầu: loss, validation/test và history đầy đủ 8 epoch |
| `baselines/cnn_run_02_aug_ft05/` | CNN fine-tune một epoch dùng làm baseline Phase 3 |
| `baselines/tracknetv2_run_01/` | TrackNet ban đầu: config, history, quét ngưỡng và đánh giá đã sửa tiền xử lý |
| `baselines/yolo_run_01/` | YOLO baseline/refinement, lịch sử, kết quả và pipeline bàn giao trước |
| `checkpoint_metadata/` | Metadata/history trích từ checkpoint, gồm bản ngoài top 3 |
| `data_audit/` | Kiểm tra annotation, sửa nhãn và chia dữ liệu |
| `nhat_ky_cnn_*.md` | Nhật ký CNN ban đầu |
| [artifact_import_manifest.json](artifact_import_manifest.json) | Nguồn và SHA-256 của các artifact còn giữ |
| `verification/` | Kết quả kiểm tra toàn vẹn và tinh gọn repo |

Các CSV `all_predictions.csv` giữ dự đoán tổng. Nếu bản tổng cũ khác các CSV theo rally, `predictions_from_rallies.csv` lưu thêm bảng ghép nguyên giá trị của các rally. Hai bảng là bằng chứng của các bản xuất khác nhau; không tự thay thế số liệu Phase 3 bằng kết quả cũ.

Hình đã chọn nằm trong `docs/figures/`, video ở `demo/videos/`. Các bản giải nén trùng, hội thoại, trạng thái tải/truyền file và cache trung gian đã được loại bỏ theo yêu cầu tinh gọn. Đây là bộ bằng chứng phục vụ báo cáo, không còn là bản sao toàn bộ lịch sử làm việc.

Khi viết kết luận, dùng giao thức chung ở `phase3/`. Các báo cáo Kalman/YOLO đời đầu có cấu hình khác và được giữ để mô tả quá trình thực nghiệm. Không chọn mô hình hay tham số bằng kết quả test.

Xem [MISSING_SOURCES.md](MISSING_SOURCES.md) về nguồn Drive chưa truy cập được.
