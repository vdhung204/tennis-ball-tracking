# Chạy demo trong repo

Cài môi trường và lấy trọng số LFS:

```powershell
python -m pip install -r requirements-demo.txt
git lfs pull
python src/demo_tracking.py --list
```

`input.mp4` là video đầu vào 177 frame của bản bàn giao, không có overlay. Demo tự đọc model và cấu hình tương ứng từ `checkpoints/manifest.json`; không cần annotation.

```powershell
python src/demo_tracking.py --model yolo --video demo/input.mp4 --camera video_001 --output demo/outputs/yolo.mp4 --device cpu
python src/demo_tracking.py --model cnn --video demo/input.mp4 --camera video_001 --output demo/outputs/cnn.mp4 --device cpu
python src/demo_tracking.py --model tracknet --video demo/input.mp4 --camera video_001 --output demo/outputs/tracknet.mp4 --device cpu
```

Dùng `--device 0` trên GPU CUDA; dùng `--rank 1`, `2` hoặc `3` để thử từng bản theo validation. Mặc định YOLO giữ pipeline trước đã bàn giao, CNN dùng fine-tune epoch 3, TrackNet giữ epoch 4 ban đầu. Lựa chọn mặc định và thứ tự lưu trữ là hai thông tin được ghi riêng trong manifest.

YOLO hiển thị bóng, hai VĐV, sân và sân thu nhỏ. CNN/TrackNet chạy kiến trúc đúng checkpoint, dùng ba frame RGB 512×288, lấy heatmap frame cuối và hậu xử lý đã đóng băng; hai frame đầu là warm-up không có dự đoán. Demo heatmap hiển thị bóng/sân, chưa bật detector người và không ghép lại âm thanh. Tất cả giữ FPS video gốc; xuất MP4, JSON tổng kết và `.points.json`.

Hiệu chỉnh sân chỉ có cho `video_001` và `video_005`; chọn camera đúng với footage. Video ở góc máy mới cần bổ sung hiệu chỉnh. Tracking dùng ngữ cảnh tương lai nên chạy offline. Chấm bóng trên sân nhỏ là phép chiếu mặt phẳng, không phải quỹ đạo 3D.

Notebook tiện chạy: [Demo_Tracking.ipynb](../notebooks/Demo_Tracking.ipynb). Ba video `videos/cnn_test.mp4`, `videos/tracknet_test.mp4`, `videos/yolo_test.mp4` dùng cùng rally test. `videos/yolo_baseline_demo.mp4` minh họa pipeline YOLO bàn giao trước. Hình báo cáo nằm ở `docs/figures/`, số liệu ở `log/phase3/`; kết quả chạy mới ghi vào `demo/outputs/`.
