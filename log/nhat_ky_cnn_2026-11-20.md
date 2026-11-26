# Nhật ký CNN ngày 20/11/2026

## 1. Mục tiêu của lần cập nhật

Ghi nhận tiến độ huấn luyện mới, phân tích việc validation loss tăng và chuẩn bị cách đọc lịch sử checkpoint để vẽ learning curves. Ngày ghi chép sử dụng múi giờ Asia/Saigon.

Các số liệu trong note được lấy từ ảnh log người thực hiện cung cấp. Đồ thị đầy đủ sẽ được tạo bằng lịch sử lưu trên Google Drive khi chạy các cell hướng dẫn trong tài liệu này.

Nhật ký nền về dữ liệu, kiến trúc và cấu hình nằm trong [nhật ký ngày 18/11/2026](nhat_ky_cnn_2026-11-18.md).

## 2. Kết quả mới được ghi nhận

Ảnh log ngày 20/11 cho thấy epoch 8 đã hoàn thành train, validation và bước lưu checkpoint lên Drive.

| Thuộc tính | Giá trị |
| --- | --- |
| Epoch hoàn thành trong ảnh | 8/20 |
| Train loss epoch 8 | 0.00074 |
| Validation loss epoch 8 | 0.00456 |
| Thời gian epoch 8 | 94,2 phút |
| Trạng thái lưu trong log | Đã lưu checkpoint lên Drive |
| Tiến độ epoch kế tiếp trong ảnh | Epoch 9, train 40/4.600 batch |
| Train loss tích lũy tại mốc đầu epoch 9 | Khoảng 0.00079 |

Giá trị train loss tại 40 batch của epoch 9 là trung bình tích lũy tại thời điểm chụp. Bảng kết quả epoch 9 cần được cập nhật sau khi train và validation hoàn thành.

## 3. Đối chiếu với các mốc đã có

| Epoch | Train loss | Validation loss | Thời gian |
| --- | ---: | ---: | --- |
| 1 | 0.06073 | 0.00664 | 92,8 phút |
| 3 | 0.00156 | 0.00392 | 91,2 phút |
| 4 | 0.00125 | 0.00339 | 91,2 phút |
| 8 | 0.00074 | 0.00456 | 94,2 phút |

Các giá trị trong bảng được chép từ output hiển thị và có độ chính xác theo cách làm tròn của log. Số liệu epoch 2, 5, 6 và 7 cần được lấy từ `history` trong checkpoint để hoàn thiện chuỗi thời gian. Ảnh cũ của epoch 5 thể hiện tiến độ train giữa epoch.

Từ epoch 4 đến epoch 8, các mức thay đổi tính theo số hiển thị là như sau.

- Train loss giảm từ 0.00125 xuống 0.00074, tương ứng khoảng 40,8%.
- Validation loss tăng từ 0.00339 lên 0.00456, chênh lệch tuyệt đối 0.00117, tương ứng khoảng 34,5%.
- So với epoch 3, validation loss epoch 8 cao hơn khoảng 16,3%.

Train loss giảm đồng thời validation loss tăng là dấu hiệu cần xem xét khả năng overfitting. Lịch sử các epoch liên tiếp và kết quả định vị bóng trên validation sẽ giúp đánh giá xu hướng này. Mức tăng ở hai mốc cách nhau bốn epoch cũng có thể bao gồm dao động qua từng epoch.

Train loss được tích lũy khi trọng số thay đổi qua các batch. Validation loss được tính bằng bộ trọng số cuối epoch ở chế độ eval trên dữ liệu validation. Khi diễn giải khoảng cách hai đường loss cần xét các điều kiện tính đó.

## 4. Lịch sử đang được lưu như thế nào

Trong vòng lặp đã xây, sau mỗi epoch hoàn thành, một record được thêm vào `history`.

```python
history.append({
    "epoch": epoch,
    "train_loss": train_loss,
    "val_loss": val_loss,
    "seconds": elapsed_seconds,
})
```

Toàn bộ danh sách được lưu trong checkpoint qua trường `history`.

| File | Nội dung liên quan |
| --- | --- |
| `last.pt` | Trọng số và lịch sử đến epoch hoàn thành gần nhất |
| `best.pt` | Trọng số được chọn theo validation loss thấp nhất và lịch sử tại thời điểm lưu |

Theo ảnh log mới nhất, mốc lưu đã hoàn thành là epoch 8. Nếu các epoch tiếp theo đã hoàn thành trước lúc đọc file, `last.pt` sẽ phản ánh mốc mới hơn.

Để vẽ lịch sử đầy đủ nhất của lượt chạy, dùng `last.pt`. Epoch có validation loss thấp nhất được xác định bằng giá trị nhỏ nhất trên toàn bộ lịch sử được khôi phục. Các epoch 5–7 có thể ảnh hưởng đến lựa chọn này, nên cần đọc lịch sử trước khi xác định epoch tốt nhất.

## 5. Mở notebook riêng để phân tích loss

Người thực hiện có thể tạo notebook Colab riêng, đặt tên `cnn_loss_analysis_2026_11_20.ipynb` và chọn runtime CPU cho công việc đọc checkpoint, lập bảng và vẽ đồ thị.

Các thao tác phân tích trong hướng dẫn dùng CPU để tải checkpoint. Các biến dành cho đồ thị có tên riêng như `plot_checkpoint` và `plot_history_df` để thể hiện mục đích sử dụng.

### Bước 1. Kết nối Drive, đọc checkpoint và xem bảng

```python
from google.colab import drive
from pathlib import Path
import torch
import pandas as pd

drive.mount("/content/drive")

PLOT_RUN_DIR = Path(
    "/content/drive/MyDrive/datasets/tennis_dataset/cnn_run_01"
)

plot_checkpoint = torch.load(
    PLOT_RUN_DIR / "last.pt",
    map_location="cpu",
    weights_only=True,
)

plot_history_df = (
    pd.DataFrame(plot_checkpoint["history"])
    .sort_values("epoch")
    .reset_index(drop=True)
)

if plot_history_df.empty:
    raise ValueError("Checkpoint có lịch sử rỗng")

print("Epoch hoàn thành của checkpoint =", plot_checkpoint["epoch"])
print("Số record lịch sử =", len(plot_history_df))
print("Cấu hình đã lưu =", plot_checkpoint["config"])

display(plot_history_df[["epoch", "train_loss", "val_loss", "seconds"]])

best_row = plot_history_df.loc[plot_history_df["val_loss"].idxmin()]
best_epoch = int(best_row["epoch"])
best_val_loss = float(best_row["val_loss"])

print("Epoch có val loss thấp nhất trong history =", best_epoch)
print("Val loss thấp nhất trong history =", best_val_loss)

expected_epochs = list(range(1, int(plot_checkpoint["epoch"]) + 1))
recorded_epochs = plot_history_df["epoch"].tolist()

if recorded_epochs != expected_epochs:
    print(
        "Cần kiểm tra lịch sử giữa các phiên huấn luyện.",
        "Các epoch được lưu trong history =",
        recorded_epochs,
    )
```

`map_location="cpu"` đưa tensor trong checkpoint về CPU. Việc kiểm tra danh sách epoch giúp phát hiện trường hợp `history` đã bị khởi tạo lại khi tiếp tục huấn luyện ở một phiên khác.

Nếu bảng thiếu một số epoch cũ, cần kiểm tra checkpoint và log từ các phiên trước. Những mốc có bằng chứng từ output có thể được ghi vào bảng đối chiếu với nguồn rõ ràng.

### Bước 2. Vẽ hai đường loss và lưu ảnh, CSV

Đồ thị được vẽ theo trục ngang là epoch, trục dọc là weighted BCE loss. Hai khung dùng thang tuyến tính và thang log để quan sát cả giá trị đầu quá trình lẫn các thay đổi nhỏ ở các epoch sau.

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax in axes:
    ax.plot(
        plot_history_df["epoch"],
        plot_history_df["train_loss"],
        "o-",
        label="Train loss",
    )
    ax.plot(
        plot_history_df["epoch"],
        plot_history_df["val_loss"],
        "o-",
        label="Validation loss",
    )
    ax.scatter(
        best_epoch,
        best_val_loss,
        color="red",
        zorder=5,
        label=f"Val thấp nhất ở epoch {best_epoch}",
    )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Weighted BCE loss")
    ax.set_xticks(plot_history_df["epoch"].tolist())
    ax.grid(alpha=0.3)
    ax.legend()

axes[0].set_title("Loss theo epoch — thang tuyến tính")
axes[1].set_title("Loss theo epoch — thang log")
axes[1].set_yscale("log")

fig.tight_layout()
fig.savefig(
    PLOT_RUN_DIR / "loss_curves.png",
    dpi=300,
    bbox_inches="tight",
)

plot_history_df.to_csv(
    PLOT_RUN_DIR / "loss_history.csv",
    index=False,
    encoding="utf-8-sig",
)

plt.show()
```

Các loss đã quan sát đều dương, phù hợp với đồ thị trục log. Hai file kết quả được ghi cùng thư mục run trên Drive.

```text
MyDrive/datasets/tennis_dataset/cnn_run_01/
├── last.pt
├── best.pt
├── loss_curves.png
└── loss_history.csv
```

## 6. Cách diễn giải biểu đồ sau khi đọc đủ lịch sử

- Train loss giảm và validation loss giảm qua nhiều epoch là dấu hiệu cả hai tập đang cải thiện theo tiêu chí loss đang dùng.
- Train loss tiếp tục giảm trong khi validation loss tăng liên tiếp là dấu hiệu cần xem xét overfitting và lựa chọn mốc dừng.
- Validation loss dao động rồi giảm trở lại cần được xem trên cả chuỗi epoch trước khi chọn cách xử lý.
- Checkpoint tốt nhất theo tiêu chí hiện tại là checkpoint có validation loss thấp nhất đã được ghi nhận.

Weighted BCE đo sự phù hợp của heatmap dự đoán với nhãn theo trọng số pixel đã chọn. Đánh giá chất lượng phát hiện bóng còn sử dụng sai số vị trí, precision, recall, F1 và phân tích false positive, đặc biệt ở các frame có nhãn rỗng.

## 7. Kiểm tra tính nhất quán nếu đã resume giữa các phiên

Khi so sánh loss giữa các phiên, cần đối chiếu cấu hình thực nghiệm.

| Thành phần | Cấu hình của lượt chạy được ghi trước đó |
| --- | --- |
| Kích thước ảnh | Rộng 512, cao 288 |
| Số frame mỗi mẫu | 3 |
| Bán kính heatmap | 2,5 pixel |
| Positive weight | 100 |
| Optimizer | Adam |
| Learning rate ban đầu | 0.0001 |
| Validation | Cùng split và quy tắc tạo chuỗi đã dùng |
| Trạng thái resume | Model, optimizer, scaler, history, best val loss và epoch được khôi phục |

Các mục trên là danh sách đối chiếu để phân tích một lần tăng loss. Ảnh log hiện tại cung cấp số liệu loss và tiến độ; việc kiểm tra cấu hình thực tế được thực hiện bằng bảng `config`, notebook và checkpoint của phiên đang chạy.

## 8. Công việc tiếp theo

1. Chạy notebook phân tích để lấy bảng history đầy đủ và hai đường loss.
2. Ghi epoch tốt nhất từ bảng và đối chiếu metadata trong `best.pt` khi chọn model đánh giá.
3. Phân tích xu hướng validation qua các epoch 5–8 và các epoch hoàn thành tiếp theo.
4. Chạy checkpoint được chọn trên validation để kiểm tra tọa độ bóng, false positive và các frame nhãn rỗng.
5. Quyết định số epoch bổ sung, early stopping hoặc điều chỉnh cấu hình dựa trên các kết quả trên.
6. Cập nhật note bằng số liệu nguyên gốc từ CSV và đồ thị đã tạo.

## 9. Đoạn mô tả tham khảo cho đồ án

Ở giai đoạn theo dõi huấn luyện, train loss tiếp tục giảm từ 0,00125 tại epoch 4 xuống 0,00074 tại epoch 8, trong khi validation loss tăng từ 0,00339 lên 0,00456. Mức tăng validation loss tương ứng khoảng 34,5% theo các giá trị được hiển thị trong log. Diễn biến này cho thấy cần phân tích thêm khả năng overfitting thông qua learning curves của toàn bộ các epoch và đánh giá định vị bóng trên validation. Lịch sử train loss, validation loss và thời gian từng epoch được lưu trong checkpoint, cho phép khôi phục và vẽ lại quá trình huấn luyện qua nhiều phiên Colab. Model được chọn theo validation loss thấp nhất đã ghi nhận và tiếp tục được đánh giá bằng các chỉ số phát hiện bóng.

Đoạn mô tả cần được cập nhật bằng bảng history đầy đủ, epoch được chọn và các chỉ số phát hiện sau khi các phép đánh giá hoàn thành.
