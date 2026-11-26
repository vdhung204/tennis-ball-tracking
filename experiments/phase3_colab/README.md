# Tiếp tục thí nghiệm CNN, TrackNetV2 và YOLO trên Colab

Kết quả lượt hoàn tất ngày 25/11/2026 ở [RESULTS.md](RESULTS.md). Fine-tune CNN và YOLO chưa vượt baseline trên test; bản YOLO trước được giữ riêng trong gói bàn giao.

Notebook chính trong repo: [CV_Phase3_YOLO.ipynb](../../notebooks/experiments/CV_Phase3_YOLO.ipynb). Số liệu chung ở `log/phase3/`, trọng số ở `checkpoints/`, hình ở `docs/figures/` và video ở `demo/videos/`.

Các script này chạy bằng hàng đợi trong notebook, in log có giới hạn tần suất và lưu log đầy đủ lên Drive. Tiến trình train không được tách khỏi cell đang chạy. Notebook khôi phục workspace đã xác minh, cài `ultralytics==8.4.218`, chuẩn bị dataset rồi chạy các job nối tiếp.

Trong phiên đã được chuẩn bị:

```python
%run /content/phase2_tools/visible_setup.py
```

Sau khi đổi runtime, bản khôi phục bền vững trên Drive dùng:

```python
from google.colab import drive
drive.mount('/content/drive')
%run /content/drive/MyDrive/tennis_cv_experiments_v3/recovery/resume_notebook.py
```

Thư mục `datasets/tennis_dataset` và `tennis_cv_experiments_v3` phải có quyền truy cập trên tài khoản mới. Gói workspace gốc, code, checkpoint và kết quả được giữ trên Drive; cache RGB là dữ liệu dẫn xuất có thể tạo lại.

## Khôi phục đúng bước đang dở

Checkpoint được lưu sau mỗi epoch. Epoch chưa lưu cần chạy lại. `restore_yolo_progress.py` nhận biết job đã hoàn tất, nạp checkpoint native cùng optimizer/scaler, và thêm `--resume` cho YOLO. Nếu epoch đã lưu nhưng validation bị ngắt, `train_yolo_phase2.py` chấm nốt validation trước khi tiếp tục epoch sau. Checkpoint native được giữ riêng trước khi Ultralytics lược bỏ optimizer để xuất inference.

`resume_notebook.py` không ghi đè hàng đợi hay kết quả đang có trong runtime. `restore_yolo_progress.py` cũng có thể khôi phục checkpoint CNN/TrackNet và các kết quả đánh giá đã lưu từ phiên trước.

## Quy trình đánh giá

- CNN và TrackNet nhận ba frame RGB ở 512×288; YOLO nhận một frame ở 1280. Chi phí đầu vào khác nhau được ghi trong báo cáo.
- Dùng cùng 4.602 frame validation và 4.673 frame test hợp lệ. Khoảng cách tâm tối đa 5 pixel trong hệ 512×288; sai vị trí tính cả FP và FN. Nhãn `uncertain` không được chấm.
- Chấm đủ ba epoch đã lưu của mỗi kiến trúc, chọn checkpoint và association trên validation. Một bản mới cần tăng tracking F1 tối thiểu 0,002 và không giảm recall so với baseline để được chọn.
- Confidence của heatmap được hiệu chỉnh bằng các mốc chung 0,02/0,06/0,12 và các mốc tương đối theo ngưỡng raw chọn trên validation. `min_conf` là mốc của log-emission, không phải bộ lọc loại điểm cứng; cần xét cả chi phí chuyển động và trạng thái mất dấu. Tracking dùng cùng thuật toán association; nội suy tối đa hai frame chỉ được chọn nếu đạt điều kiện precision trên validation. Điểm nội suy được ghi riêng.
- Ghi `frozen_selection.json` trước khi chấm test. Test không dùng để chọn lại checkpoint hoặc tham số.
- Tracking là xử lý offline, sử dụng cả ngữ cảnh tương lai. GT không được dùng để tạo quỹ đạo trong association hoặc suy luận video.

`cache_yolo_parallel.py` dùng đường đọc PIL của phiên bản Ultralytics đã ghim, với hai worker. Batch đầu kiểm tra ảnh và bbox/confidence khớp đường đọc gốc; nếu không khớp, tự trở lại đường đọc gốc. Cache heatmap dùng OpenCV và kiểm tra byte-exact với cách tiền xử lý gốc.

## Đầu ra

`phase3_evaluation/` lưu cache ứng viên, cấu hình chọn trên validation, bảng baseline/bản được chọn và ba video trên cùng các rally test. `finalize_phase3.py` tạo gói triển khai, kiểm tra tensor của model YOLO xuất gọn khớp checkpoint và chạy video MP4 không cần annotation. Kiểm tra trực quan video được thực hiện sau khi gói tạo xong.

Sân vẫn dùng hiệu chỉnh thủ công cho hai góc máy cố định. Hai VĐV dùng YOLO11s COCO person; chấm bóng trên sân nhỏ là phép chiếu 2D, không phải tọa độ 3D hoặc dự báo điểm rơi.
