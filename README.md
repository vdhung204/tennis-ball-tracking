# Tennis Ball Tracking — CNN, TrackNetV2 và YOLO

Đồ án Computer Vision so sánh ba mô hình phát hiện và theo dõi bóng tennis. Repo được tinh gọn cho **viết báo cáo, kiểm chứng số liệu và chạy demo**.

## Tài liệu và số liệu để viết báo cáo

| Nội dung | Nguồn chính |
|---|---|
| Chuẩn bị video, frame và gán nhãn CVAT | [data_preparation.docx](docs/data_preparation.docx) |
| Chia train/validation/test | [data/README.md](data/README.md), [split_manifest.json](data/split_manifest.json), [split_rallies.csv](data/split_rallies.csv) |
| Kiến trúc, quá trình thực nghiệm và giới hạn | [project_history.md](docs/project_history.md) |
| Kết quả so sánh cuối | [RESULTS.md](experiments/phase3_colab/RESULTS.md), [comparison.csv](log/phase3/comparison.csv) |
| Cấu hình chọn trên validation | [frozen_selection.json](log/phase3/frozen_selection.json) |
| Báo cáo từng checkpoint và lịch sử huấn luyện | [log/README.md](log/README.md) |
| Biểu đồ và ảnh minh họa | [docs/figures/](docs/figures/) |
| Ba checkpoint mỗi mô hình | [checkpoints/README.md](checkpoints/README.md) |
| Video so sánh và cách chạy | [demo/README.md](demo/README.md) |

## Kết quả trên giao thức chung

| Mô hình | Val F1 baseline | Val F1 được chọn | Test F1 baseline | Test F1 được chọn |
|---|---:|---:|---:|---:|
| CNN | 85,74% | 89,42% | 65,73% | 63,80% |
| TrackNetV2 | 84,30% | 84,30% | 55,29% | 55,29% |
| YOLO11s | 94,27% | 94,55% | 80,57% | 75,37% |

Chấm cùng 4.602 frame validation và 4.673 frame test, sai số tâm tối đa 5 pixel trong hệ 512×288. Loại frame `uncertain`; sai vị trí khi có bóng tính cả FP và FN. CNN/TrackNet nhận ba frame 512×288; YOLO nhận một frame ở 1280. Tracking chạy offline với ngữ cảnh tương lai.

Chọn checkpoint, ngưỡng và tracking bằng validation rồi đóng băng trước khi test. CNN và YOLO fine-tune tăng validation nhưng giảm test F1; demo YOLO mặc định giữ pipeline trước với test F1 80,57%. Sân dùng hiệu chỉnh thủ công; điểm trên sân thu nhỏ là phép chiếu 2D.

## Cấu trúc repo

```text
checkpoints/             9 checkpoint native, ranking và tracker config
data/                    Dữ liệu nguồn, script chuẩn bị và manifest split
demo/                    Video đầu vào và 4 video minh họa đã chọn
docs/                    Tài liệu, lịch sử dự án và hình cho báo cáo
experiments/phase3_colab/ Code train, resume, đánh giá và kết quả chung
log/
  baselines/             Log gốc cần thiết của CNN, TrackNetV2 và YOLO
  phase3/                Kết quả validation/test, cấu hình và lịch sử fine-tune
  checkpoint_metadata/   Metadata/history, kể cả checkpoint ngoài top 3
  data_audit/            Kiểm tra annotation và chia dữ liệu
model/                   Kiến trúc, dataset và detector người pretrained
notebooks/               Notebook huấn luyện, đánh giá và demo
src/                     Chuẩn bị dữ liệu, tracking, demo và kiểm tra toàn vẹn
tests/                   Kiểm thử dữ liệu, tracking và khôi phục
```

Các bản giải nén trùng, notebook/code sao lưu, log truyền file, hội thoại, cache và đầu ra thử đã được bỏ. Bảng dự đoán theo rally được gom thành CSV chung; những bản khác nội dung vẫn được giữ riêng. Manifest nguồn và checksum của các bằng chứng còn lại: [artifact_import_manifest.json](log/artifact_import_manifest.json). Dữ liệu nguồn và môi trường Python cục bộ được giữ, được bỏ qua bởi Git; `outputs/` và `demo/outputs/` được tạo lại khi chạy.

## Chạy demo

Trọng số dùng Git LFS:

```powershell
git lfs install
git lfs pull
python -m pip install -r requirements-demo.txt
python src/demo_tracking.py --list
python src/demo_tracking.py --model yolo --video demo/input.mp4 --camera video_001 --output demo/outputs/yolo.mp4 --device cpu
```

Đổi `--model cnn` hoặc `--model tracknet`; thêm `--rank 1`, `2`, `3` để chọn checkpoint theo validation, hoặc `--device 0` để dùng GPU. Notebook: [Demo_Tracking.ipynb](notebooks/Demo_Tracking.ipynb). Cần FFmpeg và hiệu chỉnh sân phù hợp camera.

## Kiểm chứng

```powershell
python src/verify_tracking_artifacts.py
.\venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
```

Nguồn Drive chưa truy cập được được ghi tại [MISSING_SOURCES.md](log/MISSING_SOURCES.md). Bản sao lịch sử ngoài repo tại `D:/Codex/2026-11-23/b-n/outputs/` vẫn là nguồn đối chiếu.
