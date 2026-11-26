TENNIS VISUALIZER

Đầu ra: tâm bóng và vệt quỹ đạo màu tím, hai khung VĐV, các đường sân và
điểm mốc, sân thu nhỏ có vị trí VĐV và hình chiếu của bóng.

CHẠY TRÊN COLAB
Mở TennisVisualizer_Colab.ipynb, chọn GPU T4 rồi chạy các ô theo thứ tự.
Notebook lấy gói từ:
MyDrive/datasets/tennis_dataset/yolo_run_01/tennis_visualizer
Mặc định dùng demo_input.mp4 và cấu hình camera video_001.

CHẠY BẰNG LỆNH
Yêu cầu Python 3.13, PyTorch CUDA, ultralytics==8.4.218 và FFmpeg.
Trong thư mục gói:
python run_tennis_visualizer.py --video input.mp4 --camera video_001 --output result.mp4
Trọng số, cấu hình tracking và hiệu chỉnh sân được lấy từ gói.
Đầu vào không cần annotation. Lệnh lưu MP4, vị trí từng frame và metadata.

PHẠM VI
Đây là xử lý video offline: bước chọn quỹ đạo dùng cả ngữ cảnh phía sau.
Hiệu chỉnh sân được tạo thủ công cho hai góc máy cố định video_001/video_005;
không phải mô hình tự nhận diện 14 điểm sân. Góc máy mới cần hiệu chỉnh riêng.
Vị trí VĐV được chiếu từ điểm chân bbox lên sân. Bóng ở trên không không nằm
trên mặt phẳng sân: chấm tím trên sân thu nhỏ chỉ là phép chiếu 2D, không phải
tọa độ 3D, phép đo tốc độ hoặc dự báo điểm rơi.
Các video demo dựng từ ảnh dataset được phát ở 30 fps; chưa xác minh FPS gốc.
Video MP4 đầu vào trực tiếp giữ toàn bộ frame và FPS từ metadata. Tham số tracking
được chọn trên chuỗi frame của dataset; video có nhịp lấy mẫu khác cần kiểm tra lại.

KIỂM CHỨNG
reports/ chứa số liệu detector gốc và tracking trên validation/test.
Quy tắc: cùng split và cùng frame với CNN/TrackNet; tâm bóng sai quá 5 pixel
trong hệ 512x288 tính một FP và một FN. Uncertain không được chấm.
Checkpoint và tham số được chọn trên validation rồi giữ nguyên khi chấm test.
Không sử dụng tọa độ nhãn để tạo quỹ đạo trong lệnh suy luận.
deployment_manifest.json xác nhận mọi tensor của trọng số xuất gọn khớp checkpoint.

NGUỒN
YOLO11s pretrained COCO: https://docs.ultralytics.com/models/yolo11/
Ultralytics: https://github.com/ultralytics/ultralytics (AGPL-3.0).
Kích thước sân: ITF Rules of Tennis, Rule 1:
https://itf.uberflip.com/i/623773-rules-of-tennis/5
