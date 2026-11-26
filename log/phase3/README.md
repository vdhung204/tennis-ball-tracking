# So sánh CNN, TrackNetV2 và YOLO trên giao thức chung

Checkpoint và tham số tracking được chọn trên validation trước khi chấm test. CNN/TrackNet nhận ba frame 512×288; YOLO nhận một frame ở 1280. Tracking offline dùng ngữ cảnh tương lai; sai tâm quá 5 pixel tính FP và FN.

| Mô hình được chọn | Val tracking F1 | Test tracking F1 | Test recall |
|---|---:|---:|---:|
| CNN — cnn_finetuned | 89,42% | 63,80% | 47,94% |
| TrackNetV2 — tracknet_prior | 84,30% | 55,29% | 48,84% |
| YOLO — yolo_epoch02 | 94,55% | 75,37% | 68,49% |

- `comparison.csv`, `comparison.json`, `summary.json`: baseline và mô hình được chọn.
- `frozen_selection.json`: quyết định chọn trước khi test.
- `reports/validation/`, `reports/test/`: metrics và điểm dự đoán; `reports/registry.json`: checkpoint đã chấm.
- `training_history/`: config, history và log fine-tune.
- `verification.json`, `visual_qa.json`: kiểm tra kỹ thuật gói kết quả và video.

Code tái lập nằm ở [experiments/phase3_colab/](../../experiments/phase3_colab/README.md). Trọng số nằm ở [checkpoints/](../../checkpoints/README.md). Video cùng rally nằm ở `demo/videos/{cnn,tracknet,yolo}_test.mp4`; biểu đồ ở `docs/figures/comparison/`.

CNN và YOLO fine-tune giảm test F1 so với baseline. Pipeline YOLO bàn giao trước đạt test F1 80,57% và vẫn là mặc định demo; báo cáo gốc ở `log/baselines/yolo_run_01/reports/`. Giữ nguyên kết quả test, không chọn lại tham số từ test.

Sân dùng hiệu chỉnh thủ công cho video_001/video_005; điểm trên sân thu nhỏ là phép chiếu 2D. Ba video so sánh phát ở 30 fps; MP4 đầu vào trực tiếp giữ FPS nguồn.
