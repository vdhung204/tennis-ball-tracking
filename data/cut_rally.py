import argparse
import csv
import re
import subprocess
from pathlib import Path


DATA_DIR = Path(__file__).resolve().parent
DEFAULT_TIMES_FILE = DATA_DIR / "rally_times.txt"
DEFAULT_OUTPUT_DIR = DATA_DIR / "rallies"
RALLY_ID_PATTERN = re.compile(r"^ytb_(\d+)_r\d+$", re.IGNORECASE)


def timestamp_to_seconds(timestamp: str, line_number: int) -> float:
    """Convert HH:MM:SS.mmm to seconds and validate its components."""
    try:
        hours_text, minutes_text, seconds_text = timestamp.strip().split(":")
        hours = int(hours_text)
        minutes = int(minutes_text)
        seconds = float(seconds_text)
    except ValueError as error:
        raise ValueError(
            f"Dòng {line_number}: thời gian không hợp lệ '{timestamp}'. "
            "Dùng định dạng HH:MM:SS.mmm."
        ) from error

    if hours < 0 or not 0 <= minutes < 60 or not 0 <= seconds < 60:
        raise ValueError(f"Dòng {line_number}: thời gian nằm ngoài phạm vi '{timestamp}'.")

    return hours * 3600 + minutes * 60 + seconds


def read_rallies(times_file: Path) -> list[tuple[str, str, float, int]]:
    """Read rows formatted as rally_id;start;end;label."""
    rallies = []

    with times_file.open("r", encoding="utf-8-sig", newline="") as file:
        for line_number, raw_line in enumerate(file, start=1):
            if not raw_line.strip() or raw_line.lstrip().startswith("#"):
                continue

            fields = next(csv.reader([raw_line], delimiter=";"))
            fields = [field.strip() for field in fields]
            if len(fields) != 4:
                raise ValueError(
                    f"Dòng {line_number}: cần 4 cột rally_id;start;end;label, "
                    f"nhưng nhận được {len(fields)} cột."
                )

            rally_id, start_time, end_time, _label = fields
            match = RALLY_ID_PATTERN.fullmatch(rally_id)
            if not match:
                raise ValueError(
                    f"Dòng {line_number}: mã rally không hợp lệ '{rally_id}'. "
                    "Ví dụ: ytb_001_r001."
                )

            start_seconds = timestamp_to_seconds(start_time, line_number)
            end_seconds = timestamp_to_seconds(end_time, line_number)
            duration = end_seconds - start_seconds
            if duration <= 0:
                raise ValueError(
                    f"Dòng {line_number}: thời điểm kết thúc phải sau thời điểm bắt đầu."
                )

            rallies.append((rally_id, start_time, duration, int(match.group(1))))

    if not rallies:
        raise ValueError(f"Không tìm thấy rally nào trong file: {times_file}")

    return rallies


def cut_rallies(times_file: Path, output_dir: Path, overwrite: bool = False) -> None:
    rallies = read_rallies(times_file)
    output_dir.mkdir(parents=True, exist_ok=True)

    for rally_id, start_time, duration, video_number in rallies:
        video_id = f"{video_number:03d}"
        input_video = DATA_DIR / f"source_{video_id}" / f"video_{video_id}.mp4"
        output_video = output_dir / f"{rally_id}.mp4"

        if not input_video.is_file():
            print(f"Bỏ qua {rally_id}: không tìm thấy video nguồn {input_video}")
            continue
        if output_video.exists() and not overwrite:
            print(f"Bỏ qua {rally_id}: clip đã tồn tại (dùng --overwrite để ghi đè).")
            continue

        command = [
            "ffmpeg",
            "-y" if overwrite else "-n",
            "-ss",
            start_time,
            "-i",
            str(input_video),
            "-t",
            f"{duration:.3f}",
            "-c:v",
            "libx264",
            "-crf",
            "18",
            "-preset",
            "medium",
            "-an",
            str(output_video),
        ]

        try:
            subprocess.run(command, check=True)
            print(f"Đã cắt: {output_video}")
        except FileNotFoundError as error:
            raise RuntimeError(
                "Không tìm thấy FFmpeg. Hãy cài FFmpeg và thêm ffmpeg vào PATH."
            ) from error
        except subprocess.CalledProcessError:
            print(f"Cắt thất bại: {rally_id}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Cắt các rally từ file có định dạng rally_id;start;end;label."
    )
    parser.add_argument(
        "times_file",
        nargs="?",
        type=Path,
        default=DEFAULT_TIMES_FILE,
        help=f"File mốc thời gian (mặc định: {DEFAULT_TIMES_FILE})",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help=f"Thư mục lưu clip (mặc định: {DEFAULT_OUTPUT_DIR})",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Ghi đè clip đã tồn tại.",
    )
    args = parser.parse_args()

    if not args.times_file.is_file():
        raise FileNotFoundError(f"Không tìm thấy file mốc thời gian: {args.times_file}")

    cut_rallies(args.times_file, args.output_dir, args.overwrite)


if __name__ == "__main__":
    main()
