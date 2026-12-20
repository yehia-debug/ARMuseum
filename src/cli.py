"""Command line: asset generation, calibration, demo, and image/video/webcam AR."""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from . import calibration, marker, overlay

RAW, OUTPUT, DEBUG = Path("data/raw"), Path("data/output"), Path("data/debug")


# ---------- assets ----------

def generate_assets(exhibits_path):
    marker.generate_marker(RAW / "marker_0.png", 0)
    calibration.generate_checkerboard(RAW / "checkerboard.png")
    exhibits_path.parent.mkdir(parents=True, exist_ok=True)
    if not exhibits_path.exists():  # never overwrite the user's edits
        exhibits_path.write_text(json.dumps(overlay.DEFAULT_EXHIBITS, indent=2), encoding="utf-8")
    print(f"Assets ready: {RAW / 'marker_0.png'}, {RAW / 'checkerboard.png'}, {exhibits_path}")


# ---------- per-frame pipeline ----------

def annotate(frame, K, dist, exhibits, size=0.10, axes=False, smoother=None):
    """Detect -> pose -> overlay. Returns (annotated_frame, detections)."""
    out, detections = frame, []
    found = marker.detect_markers(frame)  # detect on the clean frame, before drawing any card
    for marker_id, corners in found:
        pose = marker.estimate_pose(corners, K, dist, size)
        if pose is None:
            continue
        if smoother:
            pose = smoother.update(marker_id, *pose)
        out, quad = overlay.draw_overlay(out, marker_id, *pose, K, dist, exhibits, size, axes)
        detections.append((marker_id, corners, *pose, quad))
    if smoother:
        smoother.keep_only({marker_id for marker_id, _ in found})
    return out, detections


def save_debug(frame, detections, K, dist, size, name):
    """Write detected corners, pose axes and the raw projected card quad as separate images."""
    DEBUG.mkdir(parents=True, exist_ok=True)
    corners_img, axes_img, quad_img = frame.copy(), frame.copy(), frame.copy()
    for marker_id, corners, rvec, tvec, quad in detections:
        cv2.aruco.drawDetectedMarkers(corners_img, [corners[None]], np.array([[marker_id]]))
        cv2.drawFrameAxes(axes_img, K, dist, rvec, tvec, size * 0.6)
        if quad is not None:
            cv2.polylines(quad_img, [quad.astype(np.int32)], True, (0, 255, 0), 3, cv2.LINE_AA)
    for suffix, image in (("corners", corners_img), ("axes", axes_img), ("quad", quad_img)):
        cv2.imwrite(str(DEBUG / f"{name}_{suffix}.png"), image)


def process_image(path, out_path, args, exhibits, intrinsics=None):
    frame = cv2.imread(str(path), cv2.IMREAD_COLOR)  # IMREAD_COLOR applies EXIF rotation
    if frame is None:
        sys.exit(f"ERROR: could not read image {path}")
    K, dist = intrinsics or calibration.load_intrinsics(args.calib, *frame.shape[1::-1])
    out, detections = annotate(frame, K, dist, exhibits, args.marker_size, args.show_axes)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(out_path), out):
        sys.exit(f"ERROR: could not write {out_path}")
    if args.debug:
        save_debug(frame, detections, K, dist, args.marker_size, path.stem)
    ids = [d[0] for d in detections]
    print(f"{path} -> {out_path}  (marker IDs: {ids or 'none detected'})")


def process_video(source, out_path, args, exhibits, intrinsics=None, show=False):
    """Run AR over a video file or webcam index; optionally preview and/or record."""
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        sys.exit(f"ERROR: could not open video source {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    # shortcut: a webcam recording uses the reported FPS, so playback speed can drift.
    fps = fps if 1 <= fps <= 240 else 30.0
    smoother, writer, total, hits, debugged = marker.PoseSmoother(), None, 0, 0, False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if intrinsics is None:
                intrinsics = calibration.load_intrinsics(args.calib, *frame.shape[1::-1])
            K, dist = intrinsics
            out, detections = annotate(
                frame, K, dist, exhibits, args.marker_size, args.show_axes, smoother
            )
            total += 1
            hits += bool(detections)
            if args.debug and detections and not debugged:  # first detected frame only
                name = Path(source).stem + "_video" if isinstance(source, str) else "webcam"
                save_debug(frame, detections, K, dist, args.marker_size, name)
                debugged = True
            if out_path:
                if writer is None:
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(out_path), fourcc, fps, frame.shape[1::-1])
                    if not writer.isOpened():
                        sys.exit(f"ERROR: could not write {out_path} (use a .mp4 name)")
                writer.write(out)
            if show:
                cv2.imshow("AR Exhibit Guide (q to quit)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
    finally:
        cap.release()
        if writer:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    if total == 0:
        sys.exit(f"ERROR: no frames read from {source}")
    saved = f" -> {out_path}" if out_path else ""
    print(f"{source}{saved}  (marker detected in {hits}/{total} frames)")


# ---------- synthetic demo ----------

def render_marker_view(marker_img, size, rvec, tvec, K, width=1280, height=720):
    """Photograph the printed marker (with quiet zone) on a plain wall from a known pose."""
    shade = np.linspace(95, 150, width, dtype=np.float32)
    noise = np.random.default_rng(0).normal(0, 4, (height, width))  # fixed wall texture
    wall = np.clip(shade + noise, 0, 255).astype(np.uint8)
    scene = cv2.merge([wall, (wall * 0.97).astype(np.uint8), (wall * 0.93).astype(np.uint8)])

    # generate_marker pads 1 module on each side, so the sheet is 8/6 of the marker size.
    sheet_3d = marker.marker_object_points(size * 8 / 6)
    dst, _ = cv2.projectPoints(sheet_3d, rvec, tvec, K, np.zeros(5))
    h, w = marker_img.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32) - 0.5  # outer pixel edges
    H = cv2.getPerspectiveTransform(src, dst.reshape(4, 2).astype(np.float32))
    sheet = cv2.warpPerspective(marker_img, H, (width, height), borderValue=0)
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), H, (width, height))
    alpha = mask[:, :, None] / 255.0
    return (scene * (1 - alpha) + sheet * alpha).astype(np.uint8)


def demo_pose(tilt_x=-30.0, yaw_y=20.0, roll_z=5.0, shift_x=0.0):
    """A marker facing the camera (180 deg about X), then tilted by the given degrees."""
    R = np.diag([1.0, -1.0, -1.0])
    for axis, degrees in enumerate((tilt_x, yaw_y, roll_z)):
        vector = np.zeros(3)
        vector[axis] = np.radians(degrees)
        R = cv2.Rodrigues(vector)[0] @ R
    # Marker sits low in frame so the card above it stays visible.
    return cv2.Rodrigues(R)[0], np.array([[shift_x], [0.08], [0.60]])


def run_demo(args, exhibits):
    marker_path = RAW / "marker_0.png"
    marker_img = cv2.imread(str(marker_path))
    if marker_img is None:
        sys.exit(f"ERROR: {marker_path} missing, run --generate-assets first")
    # The scene is rendered with the pinhole model, so process it with that model too
    # (a real camera_calib.json would not match these synthetic pixels).
    K, dist = calibration.estimate_default_intrinsics(1280, 720)
    size = args.marker_size

    photo = RAW / "demo_input.png"
    cv2.imwrite(str(photo), render_marker_view(marker_img, size, *demo_pose(), K))

    clip = RAW / "demo_input.mp4"
    writer = cv2.VideoWriter(str(clip), cv2.VideoWriter_fourcc(*"mp4v"), 30, (1280, 720))
    if not writer.isOpened():
        sys.exit(f"ERROR: could not write {clip}")
    for t in np.linspace(0, 2 * np.pi, 120, endpoint=False):  # 4 s seamless loop
        pose = demo_pose(
            tilt_x=-20 + 12 * np.cos(t),
            yaw_y=30 * np.sin(t),
            roll_z=8 * np.sin(2 * t),
            shift_x=0.07 * np.sin(t),
        )
        writer.write(render_marker_view(marker_img, size, *pose, K))
    writer.release()

    process_image(photo, OUTPUT / "demo_ar.png", args, exhibits, (K, dist))
    process_video(str(clip), OUTPUT / "demo_ar.mp4", args, exhibits, (K, dist))


# ---------- command line ----------

def positive_float(text):
    value = float(text)
    if not value > 0:
        raise argparse.ArgumentTypeError("must be greater than 0")
    return value


def build_parser():
    p = argparse.ArgumentParser(prog="python -m src.cli", description="AR Exhibit Guide")
    p.add_argument("--generate-assets", action="store_true", help="marker, checkerboard, JSON")
    p.add_argument("--calibrate", metavar="DIR", help="calibrate from checkerboard photos")
    p.add_argument("--input", type=Path, help="image or video to annotate")
    p.add_argument("--all", action="store_true", help="annotate every input in data/raw")
    p.add_argument("--webcam", action="store_true", help="live preview, quit with q")
    p.add_argument("--output", type=Path, help="output file for --input or --webcam")
    p.add_argument("--marker-size", type=positive_float, default=0.10, help="side in metres")
    p.add_argument("--calib", type=Path, default=calibration.CALIB_PATH)
    p.add_argument("--exhibits", type=Path, default=RAW / "exhibits.json")
    p.add_argument("--show-axes", action="store_true", help="draw 3D pose axes")
    p.add_argument("--demo", action="store_true", help="synthesize inputs and run the pipeline")
    p.add_argument("--debug", action="store_true", help="save intermediate images to data/debug")
    return p


def process_input(path, args, exhibits, parser):
    if not path.is_file():
        parser.error(f"--input: file not found: {path}")
    is_image = path.suffix.lower() in calibration.IMAGE_EXTS
    ext = ".png" if is_image else ".mp4"
    out_path = (args.output if path == args.input else None) or OUTPUT / f"{path.stem}_ar{ext}"
    if out_path.resolve() == path.resolve():
        parser.error("--output must differ from --input")
    if is_image:
        process_image(path, out_path, args, exhibits)
    else:
        process_video(str(path), out_path, args, exhibits)


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if not (args.generate_assets or args.calibrate or args.demo or args.input or args.webcam or args.all):
        parser.print_help()
        return

    if args.generate_assets:
        generate_assets(args.exhibits)
    if args.calibrate:
        if not Path(args.calibrate).is_dir():
            parser.error(f"--calibrate: not a folder: {args.calibrate}")
        try:
            calibration.calibrate_from_images(args.calibrate, out_path=args.calib)
        except ValueError as error:
            sys.exit(f"ERROR: {error}")
    if not (args.demo or args.input or args.webcam or args.all):
        return

    if not args.exhibits.exists():
        sys.exit(f"ERROR: {args.exhibits} missing, run --generate-assets first")
    exhibits = overlay.load_exhibits(args.exhibits)

    if args.demo:
        run_demo(args, exhibits)
    if args.all:
        skip = {"checkerboard.png", *(p.name for p in RAW.glob("marker_*.png"))}
        exts = calibration.IMAGE_EXTS | {".mp4", ".mov", ".avi", ".mkv"}
        inputs = sorted(p for p in RAW.iterdir() if p.suffix.lower() in exts and p.name not in skip)
        if not inputs:
            sys.exit(f"No images or videos found in {RAW}. Put your files there and run again.")
        for path in inputs:
            process_input(path, args, exhibits, parser)
    if args.input:
        process_input(args.input, args, exhibits, parser)
    if args.webcam:
        process_video(0, args.output, args, exhibits, show=True)


if __name__ == "__main__":
    main()
