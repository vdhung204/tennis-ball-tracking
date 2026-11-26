"""Run the archived, validation-frozen models on a video without annotations."""
from __future__ import annotations

import argparse
from collections import deque
import hashlib
import json
from pathlib import Path
import sys
import time

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "src/tennis_visualizer"))


def choose_checkpoint(model, rank=None):
    manifest = json.loads((REPO / "checkpoints/manifest.json").read_text(encoding="utf-8"))
    cases = manifest["models"][model]
    if rank is None:
        tag = manifest["demo_defaults"][model]
        return next(case for case in cases if case["tag"] == tag)
    return next(case for case in cases if case["rank"] == rank)


def verify_checkpoint(case):
    checkpoint = REPO / case["path"]
    with checkpoint.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if digest != case["sha256"]:
        raise ValueError(f"Checkpoint checksum mismatch: {checkpoint}; run git lfs pull if this is a clone")
    config = json.loads((REPO / case["tracker_selection"]).read_text(encoding="utf-8"))
    if config["cache_metadata"]["sha256"] != digest:
        raise ValueError("Tracker selection belongs to another checkpoint")
    return checkpoint, config


def heatmap_candidates(probability, rgb, previous_gray):
    """Same peak extraction, NMS radius and appearance features as Phase 3."""
    import cv2
    import numpy as np
    import torch
    from torch.nn import functional as F

    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    delta = cv2.absdiff(gray, previous_gray) if previous_gray is not None else None
    flat = probability.flatten()
    raw_conf, raw_idx = flat.max(0)
    pooled = F.max_pool2d(probability[None, None], 11, 1, 5)[0, 0]
    local = torch.where((probability == pooled) & (probability >= .001), probability, -torch.ones_like(probability))
    scores, indexes = local.flatten().topk(64)
    proposals = [(float(raw_conf), int(raw_idx))] + list(zip(scores.cpu().tolist(), indexes.cpu().tolist()))
    candidates = []
    for confidence, position in proposals:
        if confidence <= 0:
            continue
        x, y = position % 512, position // 512
        if any((x - c["x"]) ** 2 + (y - c["y"]) ** 2 <= 25 for c in candidates):
            continue
        ys, xs = slice(max(0, y-2), min(288, y+3)), slice(max(0, x-2), min(512, x+3))
        patch = hsv[ys, xs]
        yellow = float(np.mean((patch[:, :, 0] >= 18) & (patch[:, :, 0] <= 48)
                               & (patch[:, :, 1] >= 40) & (patch[:, :, 2] >= 100))) if patch.size else 0.
        motion = float(delta[ys, xs].mean() / 255) if delta is not None else None
        candidates.append(dict(x=float(x), y=float(y), confidence=confidence,
                               w=1., h=1., yellow=yellow, motion=motion))
        if len(candidates) >= 20:
            break
    return candidates, gray


def run_heatmap(model_name, checkpoint, config, video, camera, output, device):
    import cv2
    import numpy as np
    import torch
    from model.trained_heatmap_models import load_heatmap_model
    from evaluate_temporal_candidates import raw_points
    from temporal_ball_tracker import associate, fill_short_gaps
    from render_tennis_visualizer import render

    torch_device = "cuda:" + device if device.isdigit() else device
    model, saved = load_heatmap_model(model_name, checkpoint, torch_device)
    epoch = saved.get("epoch")
    del saved
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise ValueError(f"Cannot open video: {video}")
    fps = capture.get(cv2.CAP_PROP_FPS)
    if not 1 <= fps <= 240:
        capture.release()
        raise ValueError("Video FPS must be between 1 and 240")
    frames, window = [], deque(maxlen=3)
    previous_gray = None
    began = time.time()
    try:
        with torch.inference_mode():
            while True:
                ok, image = capture.read()
                if not ok:
                    break
                height, width = image.shape[:2]
                rgb = cv2.cvtColor(cv2.resize(image, (512, 288), interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)
                window.append(rgb)
                candidates = []
                if len(window) == 3:
                    inputs = np.concatenate([f.transpose(2, 0, 1) for f in window], axis=0)
                    inputs = torch.from_numpy(inputs.copy()).float().div_(255).unsqueeze(0).to(torch_device)
                    with torch.autocast("cuda", dtype=torch.float16, enabled=torch_device.startswith("cuda")):
                        logits = model(inputs)[0, 2]
                    probability = torch.sigmoid(logits.float())
                    candidates, previous_gray = heatmap_candidates(probability, rgb, previous_gray)
                frame_id = len(frames)
                frames.append(dict(video=camera, rally="input_video", frame_id=frame_id,
                                   width=width, height=height, source_frame=frame_id,
                                   source_time=frame_id/fps, image_source=video.name, candidates=candidates))
                if len(frames) % 50 == 0:
                    print(f"{model_name}: {len(frames)} frames", flush=True)
    finally:
        capture.release()
    if len(frames) < 3:
        raise ValueError("CNN/TrackNet require at least 3 consecutive frames")
    points = raw_points(frames, config["raw_threshold"]) if config["method"] == "raw" else associate(frames, **config["parameters"])
    if config["max_gap"]:
        points = fill_short_gaps(points, max_gap=config["max_gap"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.with_suffix(".points.json").write_text(json.dumps(points), encoding="utf-8")
    reader = cv2.VideoCapture(str(video))

    def frame_loader(frame):
        ok, image = reader.read()
        if not ok:
            raise RuntimeError("Input ended during rendering")
        return image

    try:
        render(None, frames, points, [], REPO / "src/tennis_visualizer/court_calibration.json",
               output, fps=fps, frame_loader=frame_loader, source_timing_verified=True)
    finally:
        reader.release()
    report_path = output.with_suffix(".json")
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(model=model_name, checkpoint=str(checkpoint), epoch=epoch,
                  annotations_used_for_inference=False, source_fps=fps, output_fps=fps,
                  warmup_frames=2, player_detector_enabled=False, audio_preserved=False,
                  player_detection="disabled for heatmap demo",
                  offline_association=True, elapsed_seconds=time.time()-began)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["cnn", "tracknet", "yolo"], default="yolo")
    parser.add_argument("--rank", type=int, choices=[1, 2, 3], help="Validation rank; omit to use the recorded demo default")
    parser.add_argument("--video", type=Path)
    parser.add_argument("--camera", choices=["video_001", "video_005"], default="video_001")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu", help="cpu or CUDA index, e.g. 0")
    parser.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.list:
        manifest = json.loads((REPO / "checkpoints/manifest.json").read_text(encoding="utf-8"))
        for model, cases in manifest["models"].items():
            for case in cases:
                print(f"{model:8} {case['rank']} {case['tag']:22} val F1 {case['validation_f1']:.4%} {case['path']}")
        return
    if args.video is None:
        parser.error("--video is required unless --list is used")
    video = args.video.resolve()
    if not video.is_file():
        parser.error(f"Video does not exist: {video}")
    output = (args.output or REPO / f"demo/outputs/{args.model}_demo.mp4").resolve()
    if video == output or output.suffix.lower() != ".mp4":
        parser.error("Output must be a separate .mp4 file")
    case = choose_checkpoint(args.model, args.rank)
    checkpoint, config = verify_checkpoint(case)
    print(f"Using {case['tag']} (validation F1 {case['validation_f1']:.4%})", flush=True)
    if args.model == "yolo":
        from run_tennis_visualizer import run
        run(str(video), args.camera, str(output), str(checkpoint),
            str(REPO / "model/pretrained/yolo11s_person.pt"), str(REPO / case["tracker_selection"]),
            str(REPO / "src/tennis_visualizer/court_calibration.json"), args.device)
    else:
        run_heatmap(args.model, checkpoint, config, video, args.camera, output, args.device)


if __name__ == "__main__":
    main()
