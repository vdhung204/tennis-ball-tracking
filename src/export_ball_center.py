from pathlib import Path
import json
import math
import xml.etree.ElementTree as ET


PROJECT_DIR = Path(__file__).resolve().parent
XML_PATH = (
    PROJECT_DIR
    / "data/001/annotations/ytb_001_r002/annotations.xml"
)
OUTPUT_PATH = PROJECT_DIR / "outputs/ball_centers_r002.json"

KNOWN_TAGS = {
    "uncertain",
    "fully_occluded",
    "out_of_frame",
    "blurred_visible",
}


def main():
    root = ET.parse(XML_PATH).getroot()

    # Giữ thứ tự frame, không chỉ lấy các ảnh đã xuất sang YOLO.
    images = sorted(
        root.findall("image"),
        key=lambda node: int(node.get("id")),
    )

    records = []

    for image_node in images:
        filename = image_node.get("name")
        frame_id = int(image_node.get("id"))
        width = int(image_node.get("width"))
        height = int(image_node.get("height"))

        tags = [
            tag.get("label")
            for tag in image_node.findall("tag")
        ]
        boxes = image_node.findall("box")

        if len(tags) > 1 or any(tag not in KNOWN_TAGS for tag in tags):
            raise ValueError(f"{filename}: cần kiểm tra các Tag {tags}")

        if len(boxes) > 1:
            raise ValueError(f"{filename}: có nhiều hơn một box")

        if any(box.get("label") != "ball" for box in boxes):
            raise ValueError(f"{filename}: box không mang nhãn ball")

        status = tags[0] if tags else (
            "visible" if boxes else "unreviewed"
        )

        if status == "unreviewed":
            raise ValueError(f"{filename}: chưa có box hoặc Tag")

        if status in {"fully_occluded", "out_of_frame"} and boxes:
            raise ValueError(f"{filename}: box mâu thuẫn với {status}")

        center_x = None
        center_y = None

        if status in {"visible", "blurred_visible"}:
            if not boxes:
                raise ValueError(f"{filename}: thấy bóng nhưng thiếu box")

            box = boxes[0]
            left = float(box.get("xtl"))
            top = float(box.get("ytl"))
            right = float(box.get("xbr"))
            bottom = float(box.get("ybr"))

            valid = (
                all(math.isfinite(v) for v in (left, top, right, bottom))
                and 0 <= left < right <= width
                and 0 <= top < bottom <= height
                and float(box.get("rotation", "0")) == 0
            )
            if not valid:
                raise ValueError(f"{filename}: box không hợp lệ")

            center_x = round((left + right) / 2, 4)
            center_y = round((top + bottom) / 2, 4)

        records.append({
            "frame_id": frame_id,
            "image": filename,
            "width": width,
            "height": height,
            "status": status,
            "tags": tags,
            "center_x": center_x,
            "center_y": center_y,
            "has_center": center_x is not None,
        })

    result = {
        "rally": "ytb_001_r001",
        "coordinate_system": "original_image_pixels",
        "origin": "top_left",
        "center_definition": "bounding_box_midpoint",
        "frames": records,
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    with_center = sum(record["has_center"] for record in records)

    print(f"Tổng số frame: {len(records)}")
    print(f"Có tọa độ tâm: {with_center}")
    print(f"Không có tọa độ tâm: {len(records) - with_center}")
    print(f"Đã lưu: {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
