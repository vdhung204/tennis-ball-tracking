# Tennis Visualizer — kết quả đã kiểm chứng

Đây là kết quả giai đoạn bàn giao YOLO trước lượt fine-tune chung. So sánh cuối có đủ CNN/TrackNetV2/YOLO nằm trong [RESULTS.md](../experiments/phase3_colab/RESULTS.md); các số liệu Kalman dưới đây thuộc giao thức giai đoạn cũ.

YOLO11s pretrained COCO được fine-tune cho một lớp `tennis_ball`. Mô hình, ngưỡng và tham số tracking được chọn trên validation, sau đó giữ nguyên khi chấm test.

| Pipeline | Val precision | Val recall | Val F1 | Test precision | Test recall | Test F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| TrackNetV2 | 86.86% | 71.71% | 78.56% | 97.69% | 21.11% | 34.71% |
| TrackNetV2 + Kalman | 82.78% | 76.26% | 79.39% | 93.28% | 31.93% | 47.58% |
| YOLO detector | 78.34% | 83.74% | 80.95% | 57.64% | 61.94% | 59.72% |
| YOLO + association | 95.96% | 92.64% | 94.27% | 84.43% | 77.04% | 80.57% |

Chấm 4.602 frame validation và 4.673 frame test thuộc các cửa sổ nhân quả có ba frame liên tiếp; bỏ frame `uncertain`. Ngưỡng đúng vị trí là 5 pixel trong hệ 512×288. Sai vị trí khi có bóng tính cả FP và FN. Frame `fully_occluded`/`out_of_frame` không có điểm nhãn được coi là mẫu âm.

TrackNetV2 dùng ba frame 512×288 và Kalman nhân quả; YOLO dùng ảnh với `imgsz=1280` và association offline có ngữ cảnh tương lai. Bảng so sánh các pipeline trên cùng frame được chấm, với ngân sách đầu vào và độ trễ khác nhau. CNN lịch sử chưa được kiểm tra lại theo đầy đủ giao thức này nên không đưa vào bảng.

Cấu hình cuối: phase `refine_low_lr`, interpolation gap `0`; checkpoint chọn theo validation. Kết quả test không được dùng để chọn checkpoint hay tham số.

Trên test, 918 FN gồm 553 frame không có điểm dự đoán và 365 frame có điểm nhưng lệch quá 5 pixel. Ngoài ra có 203 cảnh báo nhầm trên frame được gán nhãn không có bóng. Đây là phân tích sau đánh giá; không dùng các lỗi test để đổi mô hình hoặc cấu hình cuối.

Đầu ra gồm tâm bóng/vệt quỹ đạo tím, hai khung VĐV, đường sân/14 điểm mốc và sân thu nhỏ. Hiệu chỉnh sân thủ công cho `video_001` và `video_005`; camera khác cần hiệu chỉnh riêng. Chấm bóng trên sân thu nhỏ chỉ là phép chiếu 2D, không phải tọa độ 3D, tốc độ hay điểm rơi.

Demo ghép từ ảnh dataset phát ở 30 fps, chưa xác minh FPS nguồn. Lệnh nhận MP4 gốc giữ toàn bộ frame/FPS trong metadata, có kiểm tra đầu ra bằng video không kèm annotation.

Chỉ có một video nguồn trong test hiện tại; cần footage độc lập để đánh giá khả năng tổng quát sang sân và camera mới. Số liệu/cấu hình/CSV giai đoạn này nằm trong `log/baselines/yolo_run_01/reports/`; lịch sử lựa chọn validation ở `log/baselines/yolo_run_01/experiments/`.

## Chạy lại

Notebook: `notebooks/TennisVisualizer_Colab.ipynb`. Bundle riêng chứa hai file trọng số và cấu hình đã đóng băng, lưu tại `MyDrive/datasets/tennis_dataset/yolo_run_01/tennis_visualizer` trên Drive tài khoản đang chạy.

Bản chạy trong repo dùng trọng số và cấu hình đã tuyển tại `checkpoints/`. Số liệu bàn giao trước nằm ở `log/baselines/yolo_run_01/reports/`:

```powershell
python -m pip install -r requirements-visualizer.txt
python src/demo_tracking.py --model yolo --video demo/input.mp4 --camera video_001 --output demo/outputs/result.mp4
```

Cần PyTorch phù hợp thiết bị và FFmpeg. Môi trường đã chạy: Colab T4, torch 2.14.1+cu130, ultralytics 8.4.218. Các file `.points.json`, `.players.json`, `.json` đi cùng MP4 chứa vị trí, trạng thái và thông tin suy luận.
