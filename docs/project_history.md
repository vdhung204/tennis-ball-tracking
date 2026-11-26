# Lịch sử phát hiện và theo dõi bóng tennis

Tổng hợp ngày 26/11/2026 từ hai phiên hội thoại cục bộ, nhật ký trong repo và các bản sao thí nghiệm. Mục tiêu là phát hiện bóng rồi liên kết vị trí thành quỹ đạo; CNN/TrackNet/YOLO là thành phần detector của pipeline.

## Dữ liệu và giao thức

Chia theo video: train gồm video 002/008 (23.000 frame), validation video 005 (5.129 frame), test video 001 (5.004 frame). Dữ liệu/split gốc được mô tả tại [data/README.md](../data/README.md), [split_manifest.json](../data/split_manifest.json) và [split_rallies.csv](../data/split_rallies.csv). Các bản kiểm tra/sửa annotation và nghiên cứu split được giữ trong `log/data_audit/`.

Frame `visible`/`blurred_visible` có tâm bóng; `fully_occluded`/`out_of_frame` không có tâm là mẫu âm; `uncertain` không được chấm. Chuỗi ba frame không đi qua ranh giới rally hoặc bước nhảy frame. Heatmap nhãn là đĩa tròn radius 2,5 pixel, ở 512×288.

Giao thức so sánh cuối: 4.602 frame validation và 4.673 frame test đủ điều kiện chung; sai tâm quá 5 pixel tính cả FP và FN. Chọn checkpoint/ngưỡng/tracking bằng validation, đóng băng trước khi test. CNN/TrackNet dùng ba frame 512×288; YOLO dùng một frame ở 1280. Đây là so sánh pipeline với chi phí đầu vào khác nhau.

## Các giai đoạn

1. **Chuẩn bị dữ liệu:** tải/cắt rally/trích frame, gán box và trạng thái trên CVAT, xuất tâm bóng và nhãn YOLO, kiểm tra annotation rồi chia video. Script chuẩn bị dữ liệu nằm trong `data/` và `src/`; bằng chứng kiểm tra annotation nằm trong `log/data_audit/`.
2. **CNN baseline, từ phiên 18/11:** xây encoder–decoder có skip connection, 10.149.635 tham số, Conv–BN–ReLU, ba frame RGB → ba heatmap logits. Dùng weighted BCE, `pos_weight=100`, Adam, LR ban đầu `1e-4`. Dừng sớm **thủ công** sau khi thấy validation loss tăng; giữ epoch 5 theo validation loss. Không mô tả thành early stopping tự động. Thử thêm một epoch với LR `5e-5` và augmentation đồng bộ; không thể quy kết hiệu quả riêng cho LR vì đồng thời đổi augmentation. Giữ cả kết quả không cải thiện.
3. **TrackNetV2, phiên từ 23/11:** bản thực sự train có 18 convolution, 11.334.147 tham số, thứ tự Conv–ReLU–BN, Adadelta và focal loss gamma 2. File `model/tracknetv2.py` là một bản khác; nạp checkpoint demo bằng [trained_heatmap_models.py](../model/trained_heatmap_models.py). Sau khi sửa sai khác tiền xử lý và đánh giá lại với OpenCV, chọn epoch 4 trên validation. Kết quả Kalman giai đoạn này không đồng nhất với association chung ở giai đoạn cuối.
4. **YOLO transfer learning và refinement:** dùng YOLO11s COCO pretrained, chuyển nhãn giữ cả mẫu âm, chọn theo point F1 validation, sau đó refinement LR thấp. Pipeline YOLO refinement epoch 3 + association offline đạt test F1 80,57%. Hai VĐV dùng một trọng số COCO person riêng. Sân dùng homography hiệu chỉnh thủ công, không có model học mốc sân.
5. **Fine-tune chung CNN/TrackNet/YOLO, hoàn tất 25/11:** ba epoch mỗi mô hình, augmentation đồng bộ và cache tiền xử lý đã đối chiếu. Huấn luyện chạy trong cell Colab với hàng đợi và log lưu bền vững. Sửa xử lý AMP tràn gradient; checkpoint/optimizer/scaler khôi phục được sau ngắt runtime. Nếu ngắt giữa epoch thì chạy lại epoch đó; nếu đã lưu nhưng chưa validation thì chấm nốt trước khi tiếp tục.
6. **Đánh giá chung và bàn giao:** chấm đủ ma trận checkpoint, chọn association trên validation rồi đóng băng. CNN chọn fine-tune epoch 3; YOLO chọn epoch 2; TrackNet giữ baseline theo điều kiện tăng F1 tối thiểu 0,002 và không giảm recall. Nội suy không đạt điều kiện chọn nên các cấu hình cuối đều `max_gap=0`. Bản YOLO trước được lưu riêng.
7. **Gom repo, 26/11:** đưa code đúng kiến trúc vào `model/`, notebook vào `notebooks/`, mã thí nghiệm vào `experiments/`, giữ ba checkpoint hiện có tốt nhất mỗi kiến trúc trong ma trận chung và toàn bộ log tìm thấy trong các bản sao. Đã tải bổ sung CNN baseline đúng hash và khôi phục history đủ tám epoch của CNN ban đầu.

8. **Tinh gọn repo, 26/11:** giữ code đang dùng, chín checkpoint, số liệu đánh giá chung, log huấn luyện và bằng chứng dữ liệu cần cho báo cáo. Gom bảng dự đoán theo rally, chọn hình/video minh họa; bỏ bản sao giải nén, hội thoại, cache và log truyền file.

## Kết quả cuối trên giao thức chung

| Mô hình | Val tracking F1 baseline | Val tracking F1 được chọn | Test tracking F1 baseline | Test tracking F1 được chọn |
|---|---:|---:|---:|---:|
| CNN | 85,74% | 89,42% | 65,73% | 63,80% |
| TrackNetV2 | 84,30% | 84,30% | 55,29% | 55,29% |
| YOLO11s | 94,27% | 94,55% | 80,57% | 75,37% |

Nguồn: [summary.json](../log/phase3/summary.json), [comparison.csv](../log/phase3/comparison.csv), [frozen_selection.json](../log/phase3/frozen_selection.json), [RESULTS.md](../experiments/phase3_colab/RESULTS.md). Validation tăng chưa chứng minh khả năng tổng quát tăng; không chọn lại ngưỡng/checkpoint theo test. YOLO trước vẫn là pipeline đã bàn giao mặc định.

Tỷ lệ bóng nhòe ở mẫu dương train khoảng 2,8%, validation 42,6%, test 37,9%. Đây là dấu hiệu lệch phân bố cần khảo sát, chưa đủ bằng chứng quy toàn bộ chênh lệch kết quả cho một nguyên nhân. Hướng tiếp theo: thêm footage độc lập, phân tích theo video/trạng thái và cải thiện dữ liệu bóng nhỏ/nhòe.

Các đánh giá cảm quan với video tham khảo trong hội thoại không phải chỉ số chính xác đã đo. Không dùng phần trăm cảm quan đó như kết quả định lượng của đồ án.

## Tra cứu để viết báo cáo và demo

- [Nhật ký và log](../log/README.md): history/config/status từng lượt, cả lượt lỗi; bảng quét validation, dự đoán và thống kê test.
- [Nguồn còn thiếu](../log/MISSING_SOURCES.md): hai thư mục thí nghiệm v2/v3 chưa truy cập được qua kết nối Drive hiện tại.
- [Checkpoint và bảng xếp hạng](../checkpoints/README.md): hash, nguồn, ba bản mỗi mô hình, phạm vi của top 3 trong ma trận validation chung.
- [Hướng dẫn demo](../demo/README.md): chạy video không cần annotation.
- [Bằng chứng nhập artifact](../log/artifact_import_manifest.json): nguồn và checksum của các bằng chứng còn giữ.

Các gói gốc trên máy tại `D:/Codex/2026-11-23/b-n/outputs/` được giữ nguyên. Vị trí Drive trong lịch sử: `datasets/tennis_dataset`, `tennis_cv_experiments_v2`, `tennis_cv_experiments_v3`. Không đưa tài khoản, token hoặc công cụ đăng nhập SSH vào repo.
