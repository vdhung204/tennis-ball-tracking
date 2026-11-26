from pathlib import Path
import math

import cv2


PROJECT_DIR = Path(__file__).resolve().parent

IMAGE_DIR = PROJECT_DIR / "data/001/frames/ytb_001_r002"
LABEL_DIR = PROJECT_DIR / "outputs/yolo_demo_r002/labels"
OUTPUT_DIR = PROJECT_DIR / "outputs/yolo_preview/ytb_001_r002"

SELECTED_IMAGES = ["000043.png", "000062.png", "000148.png"]


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    for filename in SELECTED_IMAGES:
        image_path = IMAGE_DIR / filename
        label_path = LABEL_DIR / f"{Path(filename).stem}.txt"

        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Không đọc được ảnh: {image_path}")

        # Thiếu file nhãn thì báo lỗi, không tự coi là ảnh không có bóng.
        lines = label_path.read_text(encoding="utf-8").splitlines()
        image_height, image_width = image.shape[:2]

        for line in lines:
            if not line.strip():
                continue

            parts = line.split()
            if len(parts) != 5:
                raise ValueError(f"Nhãn không đúng 5 trường: {label_path}")

            class_id = int(parts[0])
            cx, cy, bw, bh = map(float, parts[1:])

            if (
                class_id != 0
                or not all(math.isfinite(v) for v in (cx, cy, bw, bh))
                or not (0 <= cx <= 1 and 0 <= cy <= 1)
                or not (0 < bw <= 1 and 0 < bh <= 1)
            ):
                raise ValueError(f"Nhãn không hợp lệ: {label_path}")

            # Từ tọa độ chuẩn hóa trở về pixel
            center_x = cx * image_width
            center_y = cy * image_height
            box_width = bw * image_width
            box_height = bh * image_height

            left = round(center_x - box_width / 2)
            top = round(center_y - box_height / 2)
            right = round(center_x + box_width / 2)
            bottom = round(center_y + box_height / 2)

            # Box xanh lá, tâm đỏ
            cv2.rectangle(
                image, (left, top), (right, bottom),
                (0, 255, 0), 1
            )
            cv2.circle(
                image, (round(center_x), round(center_y)),
                2, (0, 0, 255), -1
            )

        output_path = OUTPUT_DIR / filename
        if not cv2.imwrite(str(output_path), image):
            raise RuntimeError(f"Không lưu được: {output_path}")

        print(f"Đã lưu: {output_path}")


if __name__ == "__main__":
    main()
