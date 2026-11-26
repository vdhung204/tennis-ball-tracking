import argparse
import re
import subprocess
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
DEFAULT_RALLIES_DIR = DATA_DIR / "rallies"
RALLY_NAME_PATTERN = re.compile(r"^ytb_(\d+)_r\d+$", re.IGNORECASE)


def extract_frames(rallies_dir: Path) -> None:
    if not rallies_dir.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục rallies: {rallies_dir}")

    rally_videos = sorted(rallies_dir.glob("*.mp4"))
    if not rally_videos:
        print(f"Không có video .mp4 trong: {rallies_dir}")
        return

    for input_video in rally_videos:
        match = RALLY_NAME_PATTERN.fullmatch(input_video.stem)
        if not match:
            print(f"Bỏ qua file không đúng tên rally: {input_video.name}")
            continue

        video_id = f"{int(match.group(1)):03d}"
        rally_name = input_video.stem
        output_dir = DATA_DIR / f"video_{video_id}" / "frames" / rally_name
        existing_frames = list(output_dir.glob("*.png")) if output_dir.is_dir() else []
        if existing_frames:
            print(f"Bỏ qua {rally_name}: đã có {len(existing_frames)} frame trong {output_dir}")
            continue

        output_dir.mkdir(parents=True, exist_ok=True)
        command = [
            "ffmpeg",
            "-n",
            "-i",
            str(input_video),
            "-map",
            "0:v:0",
            "-fps_mode",
            "passthrough",
            "-start_number",
            "0",
            str(output_dir / "%06d.png"),
        ]

        try:
            subprocess.run(command, check=True)
            print(f"Đã trích frame: {rally_name} -> {output_dir}")
        except FileNotFoundError as error:
            raise RuntimeError(
                "Không tìm thấy FFmpeg. Hãy cài FFmpeg và thêm ffmpeg vào PATH."
            ) from error
        except subprocess.CalledProcessError:
            print(f"Trích frame thất bại: {rally_name}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Trích frame từ tất cả video rally trong một thư mục."
    )
    parser.add_argument(
        "rallies_dir",
        nargs="?",
        type=Path,
        default=DEFAULT_RALLIES_DIR,
        help=f"Thư mục chứa video rally (mặc định: {DEFAULT_RALLIES_DIR})",
    )
    args = parser.parse_args()
    extract_frames(args.rallies_dir)


if __name__ == "__main__":
    main()
