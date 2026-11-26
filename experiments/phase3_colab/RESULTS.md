# Kết quả lượt fine-tune ngày 25/11/2026

Lượt này đã hoàn tất ba epoch cho mỗi mô hình CNN, TrackNetV2 và YOLO11s. Các checkpoint và cấu hình tracking được chọn trên validation, ghi vào `frozen_selection.json`, rồi mới chấm test. Bản thử nghiệm không thay thế pipeline YOLO trước đó.

| Mô hình | Val F1 baseline (%) | Val F1 được chọn (%) | Test F1 baseline (%) | Test F1 được chọn (%) |
|---|---:|---:|---:|---:|
| CNN | 85,74 | 89,42 | 65,73 | 63,80 |
| TrackNetV2 | 84,30 | 84,30 | 55,29 | 55,29 |
| YOLO11s | 94,27 | 94,55 | 80,57 | 75,37 |

Các giá trị trong bảng là F1 sau bước tracking được chọn trên validation. CNN được chọn là epoch 3; YOLO là epoch 2. TrackNet giữ checkpoint cũ epoch 4 vì các bản fine-tune không đạt điều kiện cải thiện validation. Baseline TrackNet trong bảng cũng dùng bước association mới, nên không đồng nhất với kết quả Kalman của các lượt trước.

CNN fine-tune tăng raw test F1 từ 53,41% lên 63,80%, nhưng không vượt pipeline CNN baseline có tracking (65,73%). YOLO fine-tune giảm cả raw test F1 và tracking test F1. Validation tốt hơn chưa chứng minh khả năng tổng quát tốt hơn; kết quả này không hỗ trợ thay bản YOLO đang dùng. Không chọn lại checkpoint, confidence hoặc tham số quỹ đạo theo test.

Bản YOLO trước đạt precision 84,43%, recall 77,04%, TP 3.081, FP 568, FN 918 trên test. Bản thử nghiệm đạt precision 83,79%, recall 68,49%, TP 2.739, FP 530, FN 1.260. Vẫn còn nhiều lần bỏ sót; chất lượng chưa đạt mục tiêu bám bóng liên tục như video tham khảo.

## Phạm vi phép đo

- Cùng 4.602 frame validation và 4.673 frame test hợp lệ; sai tâm quá 5 pixel trong hệ 512×288 tính cả FP và FN. Loại `uncertain` theo mask chung.
- CNN/TrackNet nhận ba frame RGB 512×288; YOLO nhận một frame ở kích thước suy luận 1280. Đây là so sánh pipeline với chi phí đầu vào khác nhau.
- Association dùng chuyển động, gia tốc, đặc trưng màu và trạng thái mất dấu, chạy offline với ngữ cảnh tương lai. GT không dùng để tạo quỹ đạo.
- Nội suy khoảng trống được xét trên validation nhưng không đạt điều kiện để bật trong các cấu hình được chọn; tất cả dùng `max_gap=0`.
- Ba video so sánh dùng cùng 773 frame từ ba rally test, phát ở 30 fps. Video MP4 đầu vào trực tiếp giữ FPS nguồn.
- Sân dùng hiệu chỉnh thủ công cho hai camera cố định. Người dùng YOLO11s COCO person; hai phần này không được fine-tune trong lượt huấn luyện bóng.

Tỷ lệ nhãn bóng nhòe trong các frame dương khác nhau đáng kể: train khoảng 2,8%, validation 42,6%, test 37,9%. Đây là một dấu hiệu cần kiểm tra độ đại diện của dữ liệu. Chưa có bằng chứng đủ để quy toàn bộ chênh lệch kết quả cho một nguyên nhân duy nhất. Hướng tiếp theo cần ưu tiên dữ liệu bóng nhỏ/nhòe và đánh giá theo từng video, thay vì chỉ kéo dài số epoch.

## Bàn giao và kiểm chứng

Drive: `MyDrive/tennis_cv_experiments_v3/delivery/TennisCV_Phase3/`.

- `baseline_visualizer/`: trọng số và tracking của bản YOLO trước, có notebook chạy video.
- `visualizer/`: checkpoint thử nghiệm đã cố định trên validation, có notebook riêng.
- `previews/`: video CNN/TrackNet/YOLO trên cùng rally; `figures/`: biểu đồ kết quả.
- `comparison.csv`, `reports/`, `training_history/`, `models/`, `code/`: số liệu, lịch sử, checkpoint và mã nguồn.
- `verification.json`: 499 tensor của model YOLO xuất gọn khớp checkpoint gốc; suy luận MP4 177 frame không dùng annotation, giữ 30 fps.
- `visual_qa.json`: kiểm tra kỹ thuật video và xem mẫu frame ở nhiều thời điểm, ghi cả giới hạn quan sát được. Đây là kiểm tra hiển thị, không phải chứng nhận độ chính xác tracking.

Các kiểm thử liên quan đã qua: 4 kiểm thử khôi phục và 8 kiểm thử scoring/tracking/hình học/player. Các checkpoint native từng epoch, optimizer và lịch sử được giữ trên Drive và có bản sao trên máy; cache RGB có thể tạo lại. Gói ZIP được kiểm tra CRC và SHA-256 sau khi tải xuống.
