from pathlib import Path
import xml.etree.ElementTree as ET

import cv2


PROJECT_DIR = Path(__file__).resolve().parent
XML_PATH = PROJECT_DIR / "data/001/annotations/ytb_001_r002/annotations.xml"
IMAGE_DIR = PROJECT_DIR / "data/001/frames/ytb_001_r002"
OUTPUT_DIR = PROJECT_DIR / "outputs/annotation_preview/ytb_001_r002"

# Chỉ kiểm tra ba ảnh trước
SELECTED_IMAGES = {"000043.png", "000061.png", "000148.png"}


def main():
    root = ET.parse(XML_PATH).getroot()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for image_node in root.findall("image"):
        filename = image_node.get("name")

        if filename not in SELECTED_IMAGES:
            continue

        image = cv2.imread(str(IMAGE_DIR / filename))
        if image is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {filename}")

        for box in image_node.findall("box"):
            if box.get("label") != "ball":
                continue

            # Tọa độ box trên ảnh gốc
            left = float(box.get("xtl"))
            top = float(box.get("ytl"))
            right = float(box.get("xbr"))
            bottom = float(box.get("ybr"))

            # OpenCV cần tọa độ nguyên để vẽ
            point1 = (round(left), round(top))
            point2 = (round(right), round(bottom))

            center = (
                round((left + right) / 2),
                round((top + bottom) / 2),
            )

            # Box xanh lá, tâm đỏ
            cv2.rectangle(image, point1, point2, (0, 255, 0), 1)
            cv2.circle(image, center, 2, (0, 0, 255), -1)

        tags = [tag.get("label") for tag in image_node.findall("tag")]
        caption = f"{filename} | tags: {', '.join(tags) or 'none'}"

        # Viền đen giúp chữ đọc được trên nhiều nền
        cv2.putText(
            image, caption, (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4
        )
        cv2.putText(
            image, caption, (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1
        )

        output_path = OUTPUT_DIR / filename
        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"Không lưu được ảnh: {output_path}")

        print(f"Đã lưu: {output_path}")


if __name__ == "__main__":
    main()
