from pathlib import Path
import json
import math
import xml.etree.ElementTree as ET


PROJECT_DIR = Path(__file__).resolve().parent

XML_PATH = (
    PROJECT_DIR
    / "data/001/annotations/ytb_001_r002/annotations.xml"
)

OUTPUT_DIR = PROJECT_DIR / "outputs/yolo_demo_r002"
LABEL_DIR = OUTPUT_DIR / "labels"

# Các ảnh này được giữ lại trong báo cáo, chưa xuất nhãn YOLO.
DEFER_TAGS = {"uncertain", "fully_occluded", "out_of_frame"}


def main():
    root = ET.parse(XML_PATH).getroot()

    label_contents = {}
    report = []

    for image_node in root.findall("image"):
        filename = image_node.get("name")
        image_width = float(image_node.get("width"))
        image_height = float(image_node.get("height"))

        tags = [
            tag.get("label")
            for tag in image_node.findall("tag")
        ]
        boxes = image_node.findall("box")

        record = {
            "image": filename,
            "tags": tags,
            "box_count": len(boxes),
        }

        if DEFER_TAGS.intersection(tags):
            record["decision"] = "deferred"
            record["reason"] = "Trạng thái cần xử lý riêng"

        elif not boxes:
            record["decision"] = "deferred"
            record["reason"] = "Không có box"

        else:
            if len(boxes) != 1:
                raise ValueError(f"{filename}: cần kiểm tra số box")

            box = boxes[0]

            if box.get("label") != "ball":
                raise ValueError(f"{filename}: box không mang nhãn ball")

            left = float(box.get("xtl"))
            top = float(box.get("ytl"))
            right = float(box.get("xbr"))
            bottom = float(box.get("ybr"))

            values = [image_width, image_height, left, top, right, bottom]
            valid = (
                all(math.isfinite(value) for value in values)
                and 0 <= left < right <= image_width
                and 0 <= top < bottom <= image_height
                and float(box.get("rotation", "0")) == 0
            )

            if not valid:
                raise ValueError(f"{filename}: tọa độ hoặc góc xoay không hợp lệ")

            # Chuyển tọa độ pixel sang tọa độ YOLO chuẩn hóa
            center_x = ((left + right) / 2) / image_width
            center_y = ((top + bottom) / 2) / image_height
            box_width = (right - left) / image_width
            box_height = (bottom - top) / image_height

            label_name = Path(filename).stem + ".txt"

            if label_name in label_contents:
                raise ValueError(f"Trùng tên file nhãn: {label_name}")

            label_contents[label_name] = (
                f"0 {center_x:.8f} {center_y:.8f} "
                f"{box_width:.8f} {box_height:.8f}\n"
            )

            record["decision"] = "exported"
            record["label_file"] = f"labels/{label_name}"

        report.append(record)

    # Không ghi đè kết quả cũ để tránh lẫn nhãn từ các lần chạy.
    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Thư mục đã tồn tại: {OUTPUT_DIR}\n"
            "Hãy đổi OUTPUT_DIR sang tên mới nếu muốn chạy lại."
        )

    LABEL_DIR.mkdir(parents=True)

    for filename, content in label_contents.items():
        (LABEL_DIR / filename).write_text(content, encoding="utf-8")

    (OUTPUT_DIR / "frame_status.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    exported = len(label_contents)
    print(f"Tổng số ảnh: {len(report)}")
    print(f"Đã xuất nhãn YOLO: {exported}")
    print(f"Tạm để riêng: {len(report) - exported}")
    print(f"Kết quả: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
