# Dữ liệu đã chia train / val / test

Áp dụng phương án A đã chốt. Các đường dẫn trong manifest tính từ thư mục gốc project.

```text
data/
├── train/
│   ├── video_002/              # 12.399 frame, 49 rally
│   │   ├── frames/<rally>/
│   │   ├── annotations/<rally>/
│   │   └── zip/
│   └── video_008/              # 10.601 frame, 51 rally
│       ├── frames/<rally>/
│       ├── annotations/<rally>/
│       └── zip/
├── val/
│   └── video_005/              # 5.129 frame, 19 rally
│       ├── frames/<rally>/
│       └── annotations/<rally>/
├── test/
│   └── video_001/              # 5.004 frame, 19 rally
│       ├── frames/<rally>/
│       ├── annotations/<rally>/
│       └── zip/
├── excluded/
│   └── video_005/              # 5.000 frame, 19 rally; giữ để dự phòng
│       ├── frames/<rally>/
│       └── annotations/<rally>/
├── split_manifest.json
└── split_rallies.csv
```

| Tập | Số frame | Số rally |
| --- | ---: | ---: |
| Train | 23.000 | 100 |
| Validation | 5.129 | 19 |
| Test | 5.004 | 19 |
| Excluded | 5.000 | 19 |
| Tổng bảo toàn | 38.133 | 157 |

- Dùng `split_manifest.json` để lấy `frames_dir`, `annotations_dir` và `xml_path` của từng rally. Tên file XML gốc được giữ nguyên, kể cả `annotations_v1.0.x.xml`.
- `original_frames_dir` và `original_xml_path` chỉ lưu nguồn gốc trước khi di chuyển; không còn là đường dẫn đầu vào hiện tại.
- Các frame và XML trong `excluded` không thuộc train/val/test. Chỉ đọc ba split cần dùng, không quét đệ quy toàn bộ `data/` để dựng tập huấn luyện.
- Giữ nguyên từng rally và thứ tự frame; tạo chuỗi TrackNet trong từng rally sau khi chia tập.
- Đây là dữ liệu nguồn ảnh + CVAT XML đã chia tập. Nhãn YOLO và metadata/heatmap cho các model được tạo ở bước chuẩn bị riêng.
- Không sửa annotation khi sắp xếp. Các vấn đề nhãn/ảnh thiếu đã phát hiện vẫn cần được rà soát; số frame trong bảng là số ảnh gốc hiện có.
- Giữ toàn bộ ZIP cũ cùng video tương ứng. Những báo cáo trong `outputs/` trước lần chuyển này có thể chứa đường dẫn nguồn cũ; manifest trong `data/` là danh sách đường dẫn hiện hành.

Nhật ký di chuyển và đối chiếu file: `log/data_audit/split_research/relocation_log.json`. Phân tích và phương án chia đã chọn nằm cùng thư mục; đường dẫn đầu vào hiện hành nằm trong `split_manifest.json`.

Kiểm tra lại video_001: bằng chứng kiểm tra và thay đổi annotation nằm trong [report.json](../log/data_audit/recheck_video_001/report.json) và [changes.json](../log/data_audit/recheck_video_001/changes.json).

Cập nhật annotation train/val: đã xử lý lỗi cấu trúc ở 37 rally và kiểm tra lại 138 rally đang dùng. Các frame uncertain vẫn cần được bỏ qua khi định vị. Xem [kết quả kiểm tra nhãn](../log/data_audit/annotation_repairs/validation.json) và [nhật ký sửa](../log/data_audit/annotation_repairs/repair_log.json); ZIP lưu bản xuất gốc trước sửa.
