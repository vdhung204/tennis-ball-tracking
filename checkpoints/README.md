# Checkpoint cho báo cáo và demo

Mỗi mô hình có **đúng 3 checkpoint native khác hash**, kèm cấu hình tracking đã chọn trên validation. Trạng thái optimizer/scaler còn trong checkpoint native; lịch sử của các bản ngoài top 3 nằm trong `log/`.

Thứ tự nằm trong [ranking.csv](ranking.csv); SHA-256, nguồn và toàn bộ ứng viên đã chấm nằm trong [manifest.json](manifest.json). Tiêu chí là tracking F1 trên **4.602 frame validation chung**, sai số tâm tối đa 5 pixel ở 512×288. Không dùng test để xếp hạng hoặc trộn kết quả từ giao thức cũ.

| Mô hình | Hạng 1 | Hạng 2 | Hạng 3 |
|---|---|---|---|
| CNN | cnn_finetuned — 89,4162% | cnn_epoch01 — 87,8318% | cnn_prior — 85,7415% |
| TrackNetV2 | tracknet_epoch03 — 84,3124% | tracknet_prior — 84,3046% | tracknet_finetuned — 83,1934% |
| YOLO11s | yolo_epoch02 — 94,5467% | yolo_prior — 94,2678% | yolo_epoch03 — 93,7387% |

CNN baseline `cnn_prior` được tải từ `cnn_run_02_aug_ft05/epoch01_after_train.pt` trên Drive, xác minh SHA-256 `91d18c44db4a3980bae4ff66df30b62865cfcdf35268889aa889944dd2ef2984`, thay `cnn_epoch02` ở hạng 3. Bộ tuyển là top 3 trong ma trận validation chung đã kiểm kê, không phải xếp hạng mọi checkpoint từng tồn tại trên Drive.

`cnn_finetuned` là epoch 3; `tracknet_finetuned` là epoch 2; `tracknet_prior` là epoch 4 ban đầu; `yolo_prior` là refinement epoch 3. Các tên gốc và hash được giữ trong manifest.

Demo mặc định: CNN `cnn_finetuned`, TrackNet `tracknet_prior`, YOLO `yolo_prior`. TrackNet epoch 3 chỉ nhỉnh hơn baseline khoảng 0,000077 F1, dưới mức tăng 0,002 theo quy tắc thí nghiệm. Bảng lưu trữ không thay [lựa chọn đóng băng](../log/phase3/frozen_selection.json).

```powershell
git lfs install
git lfs pull
python src/demo_tracking.py --list
python src/demo_tracking.py --model yolo --rank 1 --video demo/input.mp4 --device cpu
```

`model/pretrained/yolo11s_person.pt` phục vụ phát hiện người, không thuộc 9 checkpoint bóng. Bản tải tạm, checkpoint bị thay và các bản sao trùng đã được dọn; metadata và kết quả đánh giá cần cho báo cáo vẫn được giữ.
