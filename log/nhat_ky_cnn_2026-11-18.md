# Nhật ký xây dựng CNN cho phát hiện và theo dõi bóng tennis

| Nội dung | Thông tin |
| --- | --- |
| Ngày thực hiện | 18/11/2026, theo múi giờ Asia/Saigon |
| Dự án | Tennis ball tracking |
| Mục đích ghi chép | Lưu quy trình, cấu hình, kết quả quan sát và các vấn đề đã xử lý để viết đồ án |
| Nơi thực nghiệm | Notebook trên Google Colab, GPU Tesla T4 |
| Nguồn số liệu | Output và ảnh chụp màn hình của phiên Colab được cung cấp trong buổi làm việc |
| Trạng thái cuối được ghi nhận | Epoch 1 hoàn thành, epoch 2 đang huấn luyện |

## 1. Mục tiêu và phạm vi của buổi làm việc

Mục tiêu của dự án là phát hiện bóng tennis và theo dõi chuyển động của bóng qua các frame video. Hệ thống cần tạo được vị trí bóng theo thời gian và quỹ đạo chuyển động.

Trong buổi làm việc này, phần được triển khai là CNN dự đoán heatmap vị trí bóng từ ba frame liên tiếp. Các công việc thực hiện gồm chuẩn bị dữ liệu trên Colab, đọc annotation, tạo heatmap, xây Dataset và DataLoader, xây mạng, học thử trên một batch, kiểm tra lỗi và bắt đầu huấn luyện trên toàn bộ tập train.

Phần theo dõi quỹ đạo, xử lý mất phát hiện, gộp dự đoán từ các cửa sổ chồng lấn và đánh giá trên tập test thuộc kế hoạch phát triển tiếp theo.

## 2. Thống nhất pipeline trước khi xây model

Pipeline xử lý video được xác định như sau.

```text
Video tennis
    ↓
Đọc frame theo thứ tự thời gian
    ↓
Tiền xử lý và ghép ba frame liên tiếp
    ↓
CNN dự đoán ba heatmap
    ↓
Giải mã vị trí bóng và điểm dự đoán
    ↓
Gộp các dự đoán cùng thuộc một frame
    ↓
Theo dõi chuyển động qua các frame
    ↓
Quỹ đạo, video minh họa và dữ liệu tọa độ
```

Luồng huấn luyện được tổ chức như sau.

```text
Ảnh và annotation CVAT XML đã chia train/val/test
    ↓
Đọc metadata từng frame trong từng rally
    ↓
Tạo cửa sổ ba frame và lọc các cửa sổ không hợp lệ
    ↓
Dataset tạo tensor ảnh và heatmap khi lấy mẫu
    ↓
DataLoader gom mẫu thành batch
    ↓
Train một epoch → Validation → Lưu checkpoint
    ↓
Chọn checkpoint và đánh giá phát hiện, theo dõi
```

CNN hiện tại dùng tích chập 2D. Thông tin của ba frame được đưa vào bằng cách ghép các kênh màu theo thứ tự thời gian.

## 3. Kiểm tra môi trường thực thi

### 3.1. Kiểm tra ban đầu trên máy cá nhân

Output được cung cấp ở lần kiểm tra ban đầu cho thấy bản PyTorch có đuôi `+cpu` và `torch.cuda.is_available()` trả về `False`. Đây là bản PyTorch được xây dựng cho CPU.

Sau đó, môi trường huấn luyện được chuyển sang Google Colab theo kế hoạch sử dụng GPU từ đầu buổi.

### 3.2. Kiểm tra GPU trên Colab

Cell kiểm tra dùng các thông tin sau.

```python
import torch

print("PyTorch", torch.__version__)
print("CUDA available", torch.cuda.is_available())

if torch.cuda.is_available():
    print("CUDA version", torch.version.cuda)
    print("GPU name", torch.cuda.get_device_name(0))
```

Kết quả ghi nhận từ output của phiên thực nghiệm.

| Thuộc tính | Giá trị |
| --- | --- |
| PyTorch | `2.14.1+cu130` |
| CUDA của bản PyTorch | `13.0` |
| CUDA khả dụng | `True` |
| GPU | Tesla T4 |
| Bộ nhớ GPU theo giao diện Colab | Khoảng 15 GB |

Các phiên bản trên được chép theo output thực nghiệm. Khi tái lập ở phiên Colab khác, cần ghi lại thông tin môi trường của phiên đó.

## 4. Đưa dữ liệu lên Google Drive và giải nén

### 4.1. Chuẩn bị file ZIP

Ban đầu dữ liệu được tải lên dưới dạng nhiều file riêng lẻ. Sau đó, các thư mục train, val và test được gom vào một thư mục rồi nén thành một file ZIP để tải lên Drive.

Cấu trúc được ghi nhận trên Drive.

```text
MyDrive/
└── datasets/
    └── tennis_dataset/
        ├── tennis_dataset.zip
        └── split_manifest.json
```

Đường dẫn dùng trong notebook.

```python
DRIVE_DIR = Path("/content/drive/MyDrive/datasets/tennis_dataset")
ZIP_PATH = DRIVE_DIR / "tennis_dataset.zip"
```

### 4.2. Kiểm tra ZIP và dung lượng

Trước khi giải nén, notebook đọc danh sách mục trong ZIP và kiểm tra chỗ trống trên ổ Colab.

| Đại lượng | Kết quả |
| --- | ---: |
| Số file trong ZIP, bỏ qua mục thư mục | 33.375 |
| Dung lượng file sau giải nén | 29,14 GiB |
| Dung lượng trống tại thời điểm kiểm tra | 112,53 GiB |
| Tổng số mục trên thanh tiến trình giải nén | 33.670 |

Tổng số mục trên thanh tiến trình bao gồm cả thư mục. Số file trong ZIP bao gồm ảnh, annotation và các file đi kèm.

### 4.3. Kết nối Drive và giải nén

Drive được kết nối bằng `drive.mount("/content/drive")`. ZIP được giải nén vào ổ đĩa của runtime Colab bằng `zipfile.ZipFile`, với `tqdm` hiển thị tiến trình.

```python
EXTRACT_DIR = Path("/content/tennis_data")
DATA_ROOT = EXTRACT_DIR / "dataset_ball_tennis"
```

Kết quả kiểm tra cho thấy cả ba thư mục `train`, `val`, `test` đều tồn tại dưới `DATA_ROOT`.

## 5. Kiểm kê dữ liệu và xử lý khác biệt định dạng ảnh

Cấu trúc dữ liệu theo từng video và rally.

```text
dataset_ball_tennis/
├── train/
│   ├── video_002/
│   │   ├── frames/<rally>/<image>
│   │   └── annotations/<rally>/<file>.xml
│   └── video_008/
│       ├── frames/<rally>/<image>
│       └── annotations/<rally>/<file>.xml
├── val/
│   └── video_005/...
└── test/
    └── video_001/...
```

### 5.1. Vấn đề phát hiện khi đếm ảnh

Lần đếm đầu dùng `glob("*.png")`, cho kết quả train chỉ có 12.399 ảnh dù có 100 rally và 100 XML. Kiểm kê riêng từng video xác định được nguyên nhân.

| Video thuộc train | Số rally | Số ảnh | Định dạng |
| --- | ---: | ---: | --- |
| `video_002` | 49 | 12.399 | `.png` |
| `video_008` | 51 | 10.601 | `.jpg` |

Đoạn đếm ảnh được sửa để nhận các phần mở rộng `.png`, `.jpg`, `.jpeg`, với `path.suffix.lower()`.

### 5.2. Kết quả kiểm kê sau khi sửa

| Tập | Video nguồn | Số rally | Số ảnh | Số XML |
| --- | --- | ---: | ---: | ---: |
| Train | `video_002`, `video_008` | 100 | 23.000 | 100 |
| Validation | `video_005` | 19 | 5.129 | 19 |
| Test | `video_001` | 19 | 5.004 | 19 |
| Tổng | | 138 | 33.133 | 138 |

Việc chia tập đã được thực hiện theo video trước buổi xây CNN. Các chuỗi ba frame được tạo trong từng rally thuộc split tương ứng. Đối chiếu cấu trúc nguồn tại [tài liệu dữ liệu của project](../data/README.md).

Trong buổi này, train và validation được dùng để xây quy trình huấn luyện. Tập test được kiểm kê cấu trúc và số lượng ảnh.

## 6. Đọc một ảnh và annotation để kiểm tra trực quan

Chọn XML của một rally trong `train/video_008`, đọc bằng `xml.etree.ElementTree` và tìm một phần tử `<image>` có box nhãn `ball`.

Đường dẫn ảnh được dựng từ video, tên rally và tên ảnh trong XML. Bounding box được đọc qua bốn thuộc tính `xtl`, `ytl`, `xbr`, `ybr`.

Tâm bóng được tính theo trung điểm box.

$$
x_c = \frac{x_{tl}+x_{br}}{2}, \qquad
y_c = \frac{y_{tl}+y_{br}}{2}
$$

Mẫu được kiểm tra trực quan có các thông tin sau.

| Thuộc tính | Giá trị |
| --- | --- |
| Rally | `ytb_008_r001` |
| Ảnh | `000050.jpg` |
| Kích thước ảnh gốc | 1920 × 1080 |
| Tâm bóng trên ảnh gốc | `(1230.975, 579.81)` |
| Tag | Danh sách rỗng, trạng thái được suy ra là `visible` |

Notebook vẽ box màu xanh lá và dấu tâm màu đỏ, sau đó crop vùng quanh bóng để kiểm tra. Hình phóng to cho thấy box bao quanh vùng bóng bị nhòe và tâm nằm trong vùng bóng.

Đây là kiểm tra trực quan của một mẫu cụ thể. Việc kiểm kê số lượng và kiểm tra một mẫu là các bằng chứng được ghi nhận trong buổi làm việc.

## 7. Resize, chuẩn hóa và tạo heatmap nhãn

### 7.1. Cấu hình tiền xử lý

| Tham số | Giá trị |
| --- | ---: |
| Chiều rộng đích | 512 |
| Chiều cao đích | 288 |
| Số kênh màu mỗi ảnh | 3, RGB |
| Nội suy khi resize | Bilinear |
| Kiểu dữ liệu | `float32` |
| Chuẩn hóa màu | Chia cho 255, đưa về `[0, 1]` |
| Bán kính đĩa nhãn | 2,5 pixel trên ảnh đích |

### 7.2. Đổi hệ tọa độ

Tọa độ tâm bóng được scale cùng ảnh.

$$
x'_c = x_c\frac{512}{W}, \qquad
y'_c = y_c\frac{288}{H}
$$

Với mẫu `000050.jpg`, tọa độ sau resize là `(328.26, 154.616)`.

### 7.3. Tạo heatmap nhị phân

Heatmap nhãn có một đĩa tròn giá trị `1` quanh tâm bóng. Các pixel còn lại có giá trị `0`.

$$
Y(u,v)=
\begin{cases}
1, & (u-x'_c)^2+(v-y'_c)^2 \leq r^2\\
0, & \text{các vị trí còn lại}
\end{cases}
$$

Cách tạo bằng NumPy.

```python
grid_y, grid_x = np.ogrid[:TARGET_HEIGHT, :TARGET_WIDTH]

distance_squared = (
    (grid_x - scaled_x) ** 2
    + (grid_y - scaled_y) ** 2
)

heatmap = (
    distance_squared <= HEATMAP_RADIUS ** 2
).astype(np.float32)
```

Output mẫu xác nhận ảnh có shape `(288, 512, 3)`, heatmap có shape `(288, 512)` và các giá trị nhãn là `[0., 1.]`. Hình hiển thị cho thấy vùng trắng trên heatmap tương ứng với vị trí bóng sau resize.

## 8. Chuyển sang tensor và ghép ba frame

Ảnh được chuyển từ thứ tự `[H, W, C]` sang `[C, H, W]` bằng `permute(2, 0, 1)`. `contiguous()` sắp xếp dữ liệu liên tục sau phép đổi chiều.

```python
frame_tensor = (
    torch.from_numpy(image_array)
    .permute(2, 0, 1)
    .contiguous()
)

heatmap_tensor = torch.from_numpy(heatmap).unsqueeze(0)
```

Kết quả cho một frame.

| Đối tượng | Shape | Kiểu dữ liệu |
| --- | --- | --- |
| Ảnh | `[3, 288, 512]` | `torch.float32` |
| Heatmap có chiều kênh | `[1, 288, 512]` | `torch.float32` |

Sau khi chọn ba frame liên tiếp có box bóng để minh họa, ba tensor ảnh được ghép theo chiều kênh bằng `torch.cat`. Ba heatmap hai chiều được ghép bằng `torch.stack`.

```python
sequence_input = torch.cat(sequence_images, dim=0)
sequence_target = torch.stack(sequence_heatmaps, dim=0)
```

| Đối tượng của một mẫu | Shape |
| --- | --- |
| Đầu vào ba frame | `[9, 288, 512]` |
| Nhãn ba frame | `[3, 288, 512]` |

Thứ tự kênh đầu vào là `[R1, G1, B1, R2, G2, B2, R3, G3, B3]`. Ba kênh đầu ra tương ứng với ba frame theo cùng thứ tự thời gian.

## 9. Quy ước xử lý trạng thái annotation

Trạng thái `visible` được suy ra khi frame có box `ball` và danh sách tag rỗng. Các tag khác được đọc trực tiếp từ XML.

| Trạng thái | Nhãn heatmap | Quy tắc dùng trong chuỗi |
| --- | --- | --- |
| `visible` | Đĩa tròn quanh tâm box | Được sử dụng |
| `blurred_visible` | Đĩa tròn quanh tâm box | Được sử dụng |
| `fully_occluded` | Toàn bộ bằng `0` | Được sử dụng |
| `out_of_frame` | Toàn bộ bằng `0` | Được sử dụng |
| `uncertain` | Tâm được lưu là `None` trong metadata | Loại cửa sổ chứa frame này |

Với quy ước này, CNN học sự hiện diện của bóng có vị trí được gán nhãn nhìn thấy được. Phần theo dõi sẽ sử dụng lịch sử chuyển động để ước lượng trong những đoạn mất phát hiện.

Thống kê đọc từ XML trên Colab.

| Trạng thái | Train | Validation |
| --- | ---: | ---: |
| `visible` | 17.623 | 2.486 |
| `blurred_visible` | 501 | 1.842 |
| `fully_occluded` | 1.032 | 272 |
| `out_of_frame` | 782 | 31 |
| `uncertain` | 3.062 | 498 |
| Tổng | 23.000 | 5.129 |

Các trạng thái trong output thống kê đều thuộc năm nhóm trên. Tổng frame trong XML khớp số ảnh đã kiểm kê của train và validation.

## 10. Xây metadata và cửa sổ ba frame

### 10.1. Hàm `read_rally_metadata`

Hàm đọc từng phần tử `<image>` trong XML và tạo record gồm các trường sau.

```python
{
    "frame_id": 1,
    "image_path": Path(".../000001.jpg"),
    "width": 1920,
    "height": 1080,
    "status": "out_of_frame",
    "center": None,
}
```

Các kiểm tra được đưa vào hàm gồm số tag trên một frame, tập trạng thái hợp lệ, đúng một box `ball` với trạng thái nhìn thấy được, và mâu thuẫn giữa box với trạng thái che hoàn toàn hoặc ngoài khung hình.

`frame_id` được lấy từ phần số trong tên ảnh. Danh sách record được sắp xếp tăng dần theo số frame. Các frame `uncertain` được giữ trong metadata để bước tạo cửa sổ kiểm tra vị trí của chúng trong chuỗi thời gian.

### 10.2. Hàm `build_sequences`

Hàm dùng cửa sổ dài ba frame, stride bằng `1`.

```text
[1, 2, 3]
   [2, 3, 4]
      [3, 4, 5]
```

Một cửa sổ được chấp nhận khi số frame lần lượt là `[n, n+1, n+2]` và các frame có trạng thái thuộc các nhóm được dùng để tạo nhãn. Cửa sổ chứa `uncertain` được loại.

Hàm được gọi riêng cho từng rally, sau đó các chuỗi hợp lệ mới được gom vào danh sách chung của split.

### 10.3. Kết quả thử trên `ytb_008_r001`

| Đại lượng | Giá trị |
| --- | ---: |
| Tổng frame | 119 |
| `out_of_frame` | 30 |
| `fully_occluded` | 33 |
| `uncertain` | 4 |
| `visible` | 48 |
| `blurred_visible` | 4 |
| Cửa sổ trước lọc | 117 |
| Chuỗi hợp lệ | 107 |

Ba chuỗi đầu là `[1,2,3]`, `[2,3,4]`, `[3,4,5]`, với cả ba frame trong mỗi chuỗi đều mang trạng thái `out_of_frame`.

## 11. Xây Dataset và DataLoader

### 11.1. Lớp `TennisSequenceDataset`

`__len__()` trả về số chuỗi. `__getitem__(index)` thực hiện các thao tác sau cho từng frame trong chuỗi.

1. Đọc ảnh theo `image_path` và đối chiếu kích thước với XML.
2. Chuyển RGB, resize và chuẩn hóa màu.
3. Tạo tensor `[3, 288, 512]`.
4. Tạo heatmap đĩa tròn khi record có tâm bóng, hoặc heatmap toàn `0` cho các trạng thái âm đã quy định.
5. Ghép ba tensor ảnh và ba heatmap thành đầu vào và nhãn của một mẫu.

Dataset tạo dữ liệu khi được truy cập. Metadata và danh sách chuỗi được lưu trong RAM trong phiên notebook.

Thử một mẫu có bóng của rally trên cho kết quả sau.

```text
Số mẫu = 107
Chỉ số mẫu = 44
Đầu vào = [9, 288, 512]
Nhãn = [3, 288, 512]
Số pixel nhãn 1 trên từng heatmap = [0.0, 0.0, 20.0]
```

### 11.2. Gom các rally theo split

Hàm `collect_split_sequences` tìm XML trong mỗi split, dựng đường dẫn ảnh, đọc metadata, kiểm tra sự tồn tại của ảnh và tạo chuỗi theo từng rally.

| Tập | Số frame nguồn | Số rally | Số mẫu ba frame hợp lệ |
| --- | ---: | ---: | ---: |
| Train | 23.000 | 100 | 18.400 |
| Validation | 5.129 | 19 | 4.319 |

### 11.3. Cấu hình DataLoader

| Tham số | Train | Validation |
| --- | --- | --- |
| `batch_size` | 4 | 4 |
| `shuffle` | `True` | `False` |
| `num_workers` | 0 | 0 |
| `pin_memory` | `True` khi CUDA khả dụng | `True` khi CUDA khả dụng |
| Số batch | 4.600 | 1.080 |

Batch size `4` là cấu hình khởi đầu đã chọn. Việc tối ưu batch size và số tiến trình đọc dữ liệu là hướng đo đạc tiếp theo.

Shape batch đã kiểm tra.

```text
Ảnh = [4, 9, 288, 512], float32
Nhãn = [4, 3, 288, 512], float32
```

Một epoch train duyệt hết 4.600 batch. Mỗi batch thực hiện forward, tính loss, backward và bước optimizer. Validation có 1.080 batch, trong đó batch cuối có ba mẫu.

## 12. Xây kiến trúc CNN theo từng khối

Kiến trúc được xây trong notebook là CNN encoder–decoder có skip connection, nhận ba frame và dự đoán ba heatmap. Tên lớp được dùng là `TennisBallCNN`.

### 12.1. Các khối cơ bản

```text
ConvBlock
    Conv2d 3×3, stride 1, padding 1, bias=False
    → BatchNorm2d
    → ReLU

DoubleConv
    ConvBlock → ConvBlock

TripleConv
    ConvBlock → ConvBlock → ConvBlock
```

Các khối được kiểm tra lần lượt bằng một mẫu trước khi ghép thành model. Tích chập với cấu hình trên bảo toàn kích thước không gian.

### 12.2. Kích thước qua toàn bộ mạng

Trong bảng, shape có thứ tự `[B, C, H, W]`.

| Bước | Phép xử lý | Shape đầu ra |
| --- | --- | --- |
| Đầu vào | Ba frame RGB | `[B, 9, 288, 512]` |
| Encoder 1 | `DoubleConv(9, 64)` | `[B, 64, 288, 512]` |
| Pooling 1 | MaxPool `2×2`, stride `2` | `[B, 64, 144, 256]` |
| Encoder 2 | `DoubleConv(64, 128)` | `[B, 128, 144, 256]` |
| Pooling 2 | MaxPool `2×2`, stride `2` | `[B, 128, 72, 128]` |
| Encoder 3 | `DoubleConv(128, 256)` | `[B, 256, 72, 128]` |
| Pooling 3 | MaxPool `2×2`, stride `2` | `[B, 256, 36, 64]` |
| Bottleneck | `TripleConv(256, 512)` | `[B, 512, 36, 64]` |
| Upsample 1 | Nearest, scale `2` | `[B, 512, 72, 128]` |
| Skip connection 1 | Ghép với encoder 3 | `[B, 768, 72, 128]` |
| Decoder 1 | `DoubleConv(768, 256)` | `[B, 256, 72, 128]` |
| Upsample 2 | Nearest, scale `2` | `[B, 256, 144, 256]` |
| Skip connection 2 | Ghép với encoder 2 | `[B, 384, 144, 256]` |
| Decoder 2 | `DoubleConv(384, 128)` | `[B, 128, 144, 256]` |
| Upsample 3 | Nearest, scale `2` | `[B, 128, 288, 512]` |
| Skip connection 3 | Ghép với encoder 1 | `[B, 192, 288, 512]` |
| Decoder 3 | `DoubleConv(192, 64)` | `[B, 64, 288, 512]` |
| Lớp đầu ra | `Conv2d(64, 3, kernel_size=1)` | `[B, 3, 288, 512]` |

Skip connection ghép theo chiều kênh bằng `torch.cat(..., dim=1)`. Các cặp tensor được ghép có cùng kích thước batch, chiều cao và chiều rộng.

### 12.3. Số lớp và số tham số

| Phần | Số lớp `Conv2d` |
| --- | ---: |
| Ba khối encoder | 6 |
| Bottleneck | 3 |
| Ba khối decoder | 6 |
| Lớp đầu ra | 1 |
| Tổng | 16 |

Theo cách đếm các lớp tích chập, mạng có 15 lớp tích chập ẩn và một lớp tích chập đầu ra. Ngoài ra có 15 lớp BatchNorm và 15 ReLU. MaxPool và Upsample mỗi loại được áp dụng ba lần trong đường đi forward.

Output đếm tham số của model là **10.149.635 tham số**.

### 12.4. Kiểm tra forward trên GPU

Model hoàn chỉnh được đưa lên `cuda`. Forward thử với batch size `4` cho đầu ra `[4, 3, 288, 512]`, khớp shape nhãn. Kiểm tra `torch.isfinite` xác nhận logits của lần forward thử có giá trị hữu hạn.

## 13. Logits, sigmoid và hàm loss

### 13.1. Ý nghĩa đầu ra

Lớp cuối trả về logits, là điểm số thực tại mỗi pixel. Sigmoid chuyển logits thành điểm trong khoảng `[0, 1]` để hiển thị heatmap và xử lý dự đoán.

$$
p = \sigma(z) = \frac{1}{1+e^{-z}}
$$

Ba kênh đầu ra biểu diễn vị trí bóng trên ba frame. Mỗi kênh được học với nhãn nhị phân của frame tương ứng.

### 13.2. Mất cân bằng foreground và background

Một heatmap có 147.456 pixel, trong khi đĩa nhãn có khoảng 20 pixel khi nằm trọn trong ảnh. Batch được dùng để kiểm tra loss có số liệu sau.

| Đại lượng | Giá trị |
| --- | ---: |
| Tổng pixel nhãn trong batch | 1.769.472 |
| Pixel mang nhãn `1` | 235 |
| Tỷ lệ pixel mang nhãn `1` | Khoảng 0,01328% |

Hàm loss được chọn là `BCEWithLogitsLoss` với `pos_weight=100`. Giá trị 100 là siêu tham số khởi đầu của thực nghiệm.

```python
positive_weights = torch.full(
    (3, 1, 1),
    fill_value=100.0,
    device=device,
)

criterion = nn.BCEWithLogitsLoss(
    pos_weight=positive_weights,
)
```

Shape `[3, 1, 1]` cho phép broadcast trọng số theo ba kênh đầu ra trên các chiều batch và không gian.

Với cùng trọng số dương 100 ở ba kênh, loss tại một pixel có dạng sau.

$$
\ell(z,y) = -\left[100y\log(\sigma(z)) + (1-y)\log(1-\sigma(z))\right]
$$

PyTorch tính trung bình loss theo cấu hình reduction mặc định. Khi train, logits được đưa trực tiếp vào `criterion`; phép tính sigmoid được tích hợp trong `BCEWithLogitsLoss` theo cách ổn định về số học.

Lần kiểm tra loss ở chế độ đánh giá ghi nhận giá trị khoảng `0.721448`.

## 14. Optimizer, mixed precision và một bước train

Cấu hình cập nhật trọng số.

| Thành phần | Giá trị |
| --- | --- |
| Optimizer | Adam |
| Learning rate ban đầu | `1e-4` |
| Mixed precision | Bật trên CUDA, `float16` |
| Điều chỉnh scale gradient | `torch.amp.GradScaler` |
| Xóa gradient | `optimizer.zero_grad(set_to_none=True)` |

Thứ tự xử lý một batch.

```text
model.train()
    ↓
Đưa ảnh và nhãn lên GPU
    ↓
Xóa gradient đang lưu
    ↓
Forward và tính loss trong autocast
    ↓
scaler.scale(loss).backward()
    ↓
scaler.step(optimizer)
    ↓
scaler.update()
```

Giá trị loss được kiểm tra hữu hạn trước backward. Một bước train đầu tiên chạy thành công với loss khoảng `0.859999`.

`model.train()` cho BatchNorm sử dụng thống kê batch. `model.eval()` cho BatchNorm sử dụng thống kê đã tích lũy. Điều này góp phần giải thích sự khác biệt giữa giá trị loss ở hai chế độ.

## 15. Học thử lặp một batch và kiểm tra vị trí

### 15.1. Mục đích và dữ liệu dùng thử

Model được cho học lặp lại batch cố định gồm bốn mẫu, mỗi mẫu có ba frame. Sau đó heatmap dự đoán được so sánh với nhãn để kiểm tra khả năng học vị trí bóng.

Batch kiểm tra có 12 frame với heatmap nhãn chứa bóng. Số frame có heatmap nhãn rỗng trong batch này bằng `0`.

### 15.2. Học thêm 50 bước

Sau bước train đơn ban đầu, vòng lặp học thử chạy 50 bước trên cùng batch.

| Đại lượng | Giá trị gần đúng |
| --- | ---: |
| Loss đầu vòng lặp | 0,8230205 |
| Loss cuối vòng lặp | 0,5079380 |
| Thời gian hiển thị | 11 giây |
| Tốc độ hiển thị | 4,19 bước/giây |

Ở frame đầu được chọn để xem heatmap, điểm trung bình vùng bóng khoảng `0.622459`, vùng nền `0.39930233`, và điểm lớn nhất `0.6827853`.

Vị trí đỉnh dự đoán của frame này là `(250, 121)`, còn tâm đĩa nhãn khoảng `(249.3684, 121.7895)`. Sai số đo được khoảng `1.01` pixel trên ảnh resize.

### 15.3. Đánh giá cả batch sau 50 bước

Sai số được tính bằng khoảng cách Euclid giữa đỉnh heatmap và tâm vùng pixel nhãn `1`.

$$
d = \sqrt{(\hat{x}-x_{label})^2+(\hat{y}-y_{label})^2}
$$

Trong phép thử này, tâm vùng nhãn được lấy bằng trung bình tọa độ các pixel mang nhãn `1`. Khi xây đánh giá chính thức, có thể đối chiếu trực tiếp với tọa độ tâm liên tục đọc từ annotation.

| Mẫu trong batch | Frame 1 | Frame 2 | Frame 3 |
| --- | ---: | ---: | ---: |
| 0 | 1,01 px | 0,42 px | 2,00 px |
| 1 | 105,82 px | 108,00 px | 107,07 px |
| 2 | 54,57 px | 185,29 px | 171,67 px |
| 3 | 144,81 px | 151,29 px | 144,45 px |

Sai số trung bình khoảng `98.03` pixel, lớn nhất khoảng `185.29` pixel. Kiểm tra cả batch cho thấy mức độ học vị trí còn khác nhau giữa các mẫu.

### 15.4. Tiếp tục học thêm 300 bước

Model và optimizer đang dùng được tiếp tục huấn luyện trên cùng batch thêm 300 bước.

| Đại lượng | Giá trị gần đúng |
| --- | ---: |
| Loss đầu vòng lặp bổ sung | 0,5070984 |
| Loss cuối vòng lặp bổ sung | 0,3104496 |
| Thời gian hiển thị | 72 giây |
| Tốc độ hiển thị | 4,18 bước/giây |

Ở frame dùng để hiển thị, điểm trung bình vùng bóng tăng lên khoảng `0.9879715`, vùng nền giảm xuống `0.2528468`, và điểm lớn nhất đạt `0.99918324`.

Sai số sau vòng lặp bổ sung, tính bằng argmax trên heatmap sau sigmoid.

| Mẫu trong batch | Frame 1 | Frame 2 | Frame 3 |
| --- | ---: | ---: | ---: |
| 0 | 1,01 px | 0,42 px | 1,00 px |
| 1 | 0,42 px | 108,97 px | 110,27 px |
| 2 | 0,00 px | 0,35 px | 0,42 px |
| 3 | 0,00 px | 0,55 px | 0,67 px |

Sai số trung bình khoảng `18.67` pixel, lớn nhất khoảng `110.27` pixel. Mười trong mười hai frame có sai số khoảng `0–1` pixel. Hai frame còn lệch lớn thuộc mẫu 1, frame 2 và frame 3.

Các kết quả trong mục này phản ánh khả năng học trên batch đã được dùng để cập nhật trọng số. Đánh giá khả năng tổng quát hóa được thực hiện bằng validation và test trong quy trình thực nghiệm tiếp theo.

## 16. Điều tra hai dự đoán sai trong batch học thử

### 16.1. So sánh argmax trên sigmoid và logits

Với logits lớn, sigmoid có thể làm nhiều giá trị cùng bằng `1.0` theo độ chính xác số học đang dùng. Phép thử so sánh đỉnh trước và sau sigmoid được thực hiện trên hai frame bị sai.

| Frame của mẫu 1 | Sai số dùng sigmoid | Sai số dùng logits | Logit lớn nhất | Số pixel cùng đạt điểm sigmoid lớn nhất |
| --- | ---: | ---: | ---: | ---: |
| Frame 2 | 108,97 px | 109,51 px | 46,65625 | 16 |
| Frame 3 | 110,27 px | 110,84 px | 39,125 | 12 |

Phép đo ghi nhận sự bão hòa sigmoid. Đỉnh trên logits vẫn lệch xa tâm nhãn, nên bước điều tra tiếp theo tập trung vào chế độ BatchNorm và vị trí sai trên ảnh.

### 16.2. So sánh BatchNorm ở `train` và `eval`

Một bản sao model được tạo bằng `copy.deepcopy`. Bản sao chạy forward ở chế độ train với `torch.no_grad()` để so sánh với kết quả eval của cùng bộ trọng số và cùng batch.

| Frame của mẫu 1 | Sai số eval | Sai số train | Logit đỉnh eval | Logit đỉnh train |
| --- | ---: | ---: | ---: | ---: |
| Frame 2 | 109,51 px | 109,51 px | 46,66 | 51,22 |
| Frame 3 | 110,84 px | 110,84 px | 39,12 | 43,03 |

Sai số ở hai chế độ gần như tương đương trong phép thử này. Kết quả được dùng để chuyển sang kiểm tra trực quan hai frame.

### 16.3. Kiểm tra vị trí trên ảnh

Ảnh được phóng vùng bao quanh cả tâm nhãn và đỉnh dự đoán. Kết quả quan sát cho thấy tâm nhãn nằm tại bóng nhỏ phía sân xa, còn đỉnh dự đoán nằm trên cánh tay của người chơi gần máy.

Đây là trường hợp false positive ở vị trí người chơi. Kết quả này được ghi nhận như một lỗi của model tại giai đoạn học thử, cần tiếp tục theo dõi trong đánh giá sau huấn luyện toàn bộ dữ liệu.

## 17. Khởi tạo lượt huấn luyện chính thức

Sau học thử, model và optimizer được khởi tạo mới cho lượt train trên toàn bộ tập dữ liệu.

| Tham số | Giá trị |
| --- | --- |
| Seed | 42 |
| Thành phần đặt seed | `random`, NumPy, PyTorch, CUDA |
| Model | `TennisBallCNN` |
| Optimizer | Adam |
| Learning rate | `1e-4` |
| Loss | `BCEWithLogitsLoss` |
| Positive weight | 100 cho cả ba kênh |
| Batch size | 4 |
| Mixed precision | Bật trên CUDA |
| Số epoch mục tiêu của vòng lặp đang chạy | 20 |

Mốc một epoch được đề xuất ban đầu để đo thời gian toàn bộ quy trình. Sau trao đổi, vòng lặp được đặt thành 20 epoch. Thời gian thực đo được sau epoch 1 dẫn đến hướng ưu tiên đánh giá checkpoint ở các epoch đầu rồi quyết định lượng huấn luyện bổ sung.

## 18. Hàm train và validation theo epoch

### 18.1. `train_one_epoch`

Hàm chuyển model sang chế độ train, duyệt DataLoader, đưa dữ liệu lên GPU, thực hiện forward và backward bằng mixed precision, sau đó cập nhật trọng số với Adam qua GradScaler.

Loss từng batch được kiểm tra hữu hạn. Trung bình theo mẫu được tính theo công thức sau.

$$
L_{epoch} = \frac{\sum_b L_b N_b}{\sum_b N_b}
$$

Trong đó `L_b` là loss trung bình của batch, `N_b` là số mẫu của batch. Với kích thước nhãn cố định, cách tính này tổng hợp đúng trọng số của batch cuối có thể có ít mẫu hơn.

### 18.2. `validate_one_epoch`

Hàm dùng `@torch.no_grad()` và `model.eval()`, duyệt validation rồi tính weighted BCE trung bình theo cùng công thức trên. Vai trò của validation là đánh giá bộ trọng số sau một epoch và cung cấp tiêu chí chọn checkpoint.

Trọng số được học qua các bước optimizer trên train. Validation tác động gián tiếp qua lựa chọn checkpoint, điều chỉnh siêu tham số và quyết định thời gian huấn luyện.

Vòng lặp đã viết chọn checkpoint theo validation loss thấp nhất. Cơ chế early stopping là hướng có thể bổ sung khi theo dõi diễn biến qua nhiều epoch.

### 18.3. Giải thích loss trên thanh tiến trình

Giá trị hiển thị trong hàm train là trung bình tích lũy từ đầu epoch.

```python
average_loss = total_loss / total_samples
progress.set_postfix(loss=f"{average_loss:.5f}")
```

Khi đã có nhiều batch, một batch mới tác động nhỏ hơn đến trung bình tích lũy. Việc làm tròn năm chữ số thập phân cũng làm số hiển thị thay đổi chậm. Trong buổi làm việc, người thực hiện xác nhận loss vẫn tiếp tục giảm với mức thay đổi nhỏ.

Một cách hiển thị đã được đề xuất là đưa cả `batch_loss` và `epoch_loss` lên thanh tiến trình để theo dõi hai đại lượng.

## 19. Lưu checkpoint trên Google Drive

Thư mục được cấu hình trong notebook.

```text
/content/drive/MyDrive/datasets/tennis_dataset/cnn_run_01/
├── last.pt
└── best.pt
```

| File | Vai trò |
| --- | --- |
| `last.pt` | Trạng thái tại epoch hoàn thành gần nhất, dùng để tiếp tục huấn luyện |
| `best.pt` | Trạng thái có validation loss thấp nhất trong các epoch đã đánh giá |

Mỗi checkpoint gồm các trường sau.

```python
{
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict(),
    "scaler_state_dict": scaler.state_dict(),
    "best_val_loss": best_val_loss,
    "history": history,
    "config": {
        "model_name": "TennisBallCNN",
        "target_width": TARGET_WIDTH,
        "target_height": TARGET_HEIGHT,
        "heatmap_radius": HEATMAP_RADIUS,
        "pos_weight": POS_WEIGHT,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "seed": SEED,
    },
}
```

Hàm lưu ghi vào file đuôi `.tmp` trong cùng thư mục rồi đổi tên thành đích. Mỗi lần lưu được thực hiện sau khi train và validation của epoch hoàn thành.

Tiêu chí “best” trong lượt chạy này là validation loss thấp nhất. Việc chọn model theo F1 hoặc sai số định vị thuộc kế hoạch đánh giá tiếp theo.

## 20. Kết quả huấn luyện chính thức đã ghi nhận

### 20.1. Epoch 1 hoàn thành

Output được cung cấp có các giá trị sau.

```text
Epoch 1/20
Train loss = 0.06073
Val loss = 0.00664
Thời gian = 92.8 phút
Đã lưu checkpoint lên Drive
```

Log xác nhận quy trình đã đi qua train, validation và bước lưu checkpoint của epoch 1. Ở epoch đầu tiên, `last.pt` và `best.pt` cùng tương ứng với bộ trọng số của epoch này.

Train loss là trung bình được tích lũy khi trọng số thay đổi qua các batch. Validation loss được đo bằng bộ trọng số cuối epoch trên tập val ở chế độ eval. Khi diễn giải độ lớn hai giá trị, cần xét các điều kiện tính này và phân bố dữ liệu của từng tập.

### 20.2. Epoch 2 ở lần cập nhật cuối

Ảnh tiến trình gần nhất cho thấy epoch 2 đã xử lý `2159/4600` batch train, khoảng 47%, với train loss trung bình tích lũy khoảng `0.00331`.

| Đại lượng epoch 2 | Giá trị đã ghi nhận |
| --- | --- |
| Tiến độ train trong ảnh | 2.159/4.600 batch |
| Train loss hiển thị | Khoảng 0,00331 |
| Validation loss cuối epoch | Cần bổ sung từ log khi epoch hoàn thành |
| Checkpoint cuối epoch 2 | Cần xác nhận từ output lưu và file trên Drive |

Giá trị `0.00331` là trung bình tại thời điểm chụp tiến trình. Bảng kết quả hoàn chỉnh của epoch 2 cần được cập nhật sau khi vòng train và validation kết thúc.

### 20.3. Thời gian chạy và quyết định theo dõi

Nếu duy trì thời gian khoảng 92,8 phút cho mỗi epoch, 20 epoch tương ứng khoảng 30,9 giờ. Đây là phép ngoại suy từ epoch đầu và có thể thay đổi theo runtime, tốc độ đọc dữ liệu và các cấu hình thực thi.

Hướng được thống nhất sau khi có số liệu thời gian là ưu tiên hoàn thành epoch đang chạy, lưu checkpoint rồi đánh giá vị trí bóng trên validation. Kết quả đánh giá sẽ được dùng để quyết định lượng huấn luyện bổ sung và các điều chỉnh cần thiết.

## 21. Tiếp tục huấn luyện ở phiên Colab khác

Quy trình tiếp tục đã được chuẩn bị để sử dụng khi có phiên GPU tiếp theo.

1. Kết nối Drive và kiểm tra checkpoint.
2. Giải nén dữ liệu vào ổ runtime mới.
3. Chạy các định nghĩa metadata, chuỗi, Dataset, DataLoader, model, train và validation.
4. Dùng cấu hình ảnh, nhãn và loss tương ứng với `config` trong checkpoint.
5. Khởi tạo model, optimizer, scaler rồi nạp trạng thái đã lưu.
6. Khôi phục `history`, `best_val_loss` và bắt đầu từ epoch kế tiếp.

Đoạn nạp trạng thái đã được hướng dẫn.

```python
checkpoint = torch.load(
    RUN_DIR / "last.pt",
    map_location=device,
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
scaler.load_state_dict(checkpoint["scaler_state_dict"])

history = checkpoint["history"]
best_val_loss = checkpoint["best_val_loss"]
start_epoch = checkpoint["epoch"] + 1
```

Checkpoint hiện lưu theo epoch. Nếu phiên bị ngắt trong epoch 3 sau khi epoch 2 đã được lưu, lần tiếp tục dùng `last.pt` của epoch 2 và thực hiện lại epoch 3.

Quy trình nạp checkpoint ở phiên mới là hướng dẫn đã chuẩn bị. Bằng chứng thực thi việc resume cần được bổ sung sau lần chạy tiếp theo.

## 22. Thuật ngữ đã trao đổi trong buổi làm việc

| Thuật ngữ | Ý nghĩa trong thực nghiệm |
| --- | --- |
| Encoder | Các khối học đặc trưng và giảm dần độ phân giải không gian |
| Bottleneck | Khối xử lý đặc trưng ở độ phân giải nhỏ nhất của mạng |
| Decoder | Các khối tăng độ phân giải để tạo bản đồ dự đoán vị trí |
| Feature map | Bản đồ phản ứng của một đặc trưng trên các vị trí không gian |
| Channel | Chiều chứa màu hoặc các bản đồ đặc trưng |
| Kernel | Bộ lọc tích chập có tham số được học |
| Stride | Bước dịch chuyển của phép xử lý trên lưới ảnh |
| Padding | Phần bổ sung ở biên khi thực hiện tích chập |
| BatchNorm | Chuẩn hóa theo kênh, có tham số điều chỉnh được học và thống kê dùng khi eval |
| ReLU | Hàm `max(0, x)` tạo tính phi tuyến |
| MaxPool | Lấy giá trị lớn nhất trong một vùng để giảm kích thước |
| Upsample | Tăng kích thước không gian của bản đồ đặc trưng |
| Skip connection | Đưa đặc trưng encoder sang decoder ở độ phân giải tương ứng |
| Logit | Điểm số thô trước sigmoid |
| Sigmoid | Hàm chuyển điểm số thực về khoảng `[0, 1]` |
| Loss | Đại lượng đo sai lệch giữa dự đoán và nhãn theo tiêu chí đã chọn |
| Gradient | Đạo hàm của loss theo các tham số dùng trong tối ưu |
| Optimizer | Thuật toán cập nhật tham số từ gradient |
| Learning rate | Hệ số điều khiển độ lớn bước cập nhật của optimizer |
| Batch | Nhóm mẫu được xử lý trong một bước huấn luyện |
| Epoch | Một lượt duyệt toàn bộ tập train |
| Mixed precision | Kết hợp các kiểu số để giảm bộ nhớ và tận dụng khả năng tính toán GPU |
| GradScaler | Điều chỉnh scale gradient khi dùng mixed precision |
| Overfitting | Hiện tượng học tốt train nhưng khả năng xử lý dữ liệu ngoài train giảm |
| Checkpoint | Trạng thái lưu để đánh giá hoặc tiếp tục huấn luyện |

## 23. Các việc cần hoàn thành và bằng chứng cần lưu

### 23.1. Hoàn thiện hồ sơ thực nghiệm

- Xuất notebook đầy đủ từ Colab về repository, kèm output cần thiết.
- Cập nhật bảng epoch với train loss, validation loss, thời gian và checkpoint được chọn.
- Lưu ảnh loss, ảnh đối chiếu heatmap, ảnh false positive và các log kiểm tra vào hồ sơ đồ án.
- Thực hiện một lần resume và ghi nhận epoch được tiếp tục cùng kết quả lưu tiếp theo.

Tại thời điểm viết nhật ký, bản [notebook CNN trong workspace](../notebooks/cnn/cnn_tracking_ball_tennis.ipynb) chứa cell kiểm tra môi trường và output lỗi thiếu `torch` từ lần chạy cục bộ. Phần triển khai đầy đủ được thể hiện qua các cell và output Colab đã trao đổi trong buổi làm việc. Bước đồng bộ notebook Colab về repo sẽ hoàn thiện mã nguồn tái lập cho nhật ký này.

### 23.2. Đánh giá phát hiện bóng

- Nạp checkpoint được chọn và chạy trên validation.
- Thống nhất cách lấy ứng viên vị trí từ heatmap và ngưỡng điểm dự đoán.
- Gộp các dự đoán từ cửa sổ chồng lấn để mỗi frame có một kết quả dùng trong đánh giá.
- Đổi tọa độ về ảnh gốc và đối chiếu tâm bóng trong annotation.
- Tính precision, recall, F1 và sai số vị trí với quy tắc đánh giá được ghi rõ.
- Đánh giá các frame có heatmap nhãn rỗng và phân tích lỗi phát hiện nhầm.
- Dùng tập test để báo cáo kết quả cuối sau khi chọn cấu hình từ train và validation.

Các ngưỡng điểm và sai số vị trí của đánh giá chính thức cần được xác lập trong bước này. Các sai số trên batch học thử trong nhật ký được đo trên ảnh resize và dùng để chẩn đoán quá trình triển khai.

### 23.3. Hoàn thiện theo dõi chuyển động

- Xây cơ chế sử dụng lịch sử vị trí để tạo quỹ đạo và xử lý điểm dự đoán bất hợp lý.
- Xác định quy tắc ước lượng khi mất phát hiện ngắn hạn, mất dấu và bắt lại bóng.
- Biểu diễn rõ vị trí phát hiện được và vị trí ước lượng trong dữ liệu kết quả.
- Tạo video minh họa và thống kê độ liên tục quỹ đạo.

### 23.4. Đo hiệu năng và tổ chức so sánh

- Đo thời gian đọc dữ liệu, thời gian xử lý GPU và bộ nhớ để lựa chọn batch size, `num_workers` phù hợp.
- Ghi lại phiên bản thư viện và cấu hình phần cứng của các lần thực nghiệm.
- Xác định cấu hình CNN trong nhật ký này khi tổ chức so sánh với các mô hình còn lại của đồ án.
- Dùng cùng split và cùng quy tắc đánh giá khi so sánh các phương pháp.

## 24. Đoạn mô tả tham khảo để đưa vào đồ án

Trong thực nghiệm, mô hình CNN encoder–decoder có skip connection được xây dựng để định vị bóng tennis từ chuỗi ba frame liên tiếp. Mỗi frame được chuyển sang RGB, resize về 512 × 288 và chuẩn hóa về khoảng [0, 1]. Ba ảnh được ghép theo chiều kênh tạo tensor đầu vào 9 × 288 × 512. Nhãn đầu ra gồm ba heatmap nhị phân có đĩa tròn bán kính 2,5 pixel quanh tâm bóng của từng frame. Các cửa sổ chứa trạng thái uncertain được loại, còn frame bóng bị che hoàn toàn hoặc ngoài khung hình được gán heatmap rỗng.

Tập train gồm 23.000 frame thuộc 100 rally, tạo được 18.400 mẫu ba frame hợp lệ. Tập validation gồm 5.129 frame thuộc 19 rally, tạo được 4.319 mẫu. Mạng gồm 16 lớp tích chập với 10.149.635 tham số. Quá trình huấn luyện sử dụng Adam với learning rate 10⁻⁴, batch size 4 và weighted binary cross entropy với trọng số dương 100. Thực nghiệm chạy trên GPU Tesla T4 của Google Colab với mixed precision. Epoch đầu đạt train loss 0,06073 và validation loss 0,00664, thời gian 92,8 phút. Các chỉ số phát hiện, sai số định vị trên validation/test và kết quả theo dõi quỹ đạo là những nội dung cần bổ sung khi hoàn thiện đánh giá hệ thống.

Đoạn mô tả này cần được cập nhật bằng kết quả cuối cùng và notebook đã lưu khi hoàn thiện báo cáo.
