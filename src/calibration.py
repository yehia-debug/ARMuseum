"""Checkerboard generation, one-time camera calibration and fallback intrinsics."""

import json
import sys
from pathlib import Path

import cv2
import numpy as np

CALIB_PATH = Path("data/raw/camera_calib.json")
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".bmp"}


def generate_checkerboard(path, cols=9, rows=6, square_px=80):
    """Save a printable board with `cols` x `rows` INNER corners (one more square each way)."""
    y, x = np.indices(((rows + 1) * square_px, (cols + 1) * square_px)) // square_px
    board = np.where((x + y) % 2 == 0, 0, 255).astype(np.uint8)
    # The white margin is required: corner detection fails when black squares touch the edge.
    board = cv2.copyMakeBorder(board, *[square_px] * 4, cv2.BORDER_CONSTANT, value=255)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), board):
        raise OSError(f"Could not write {path}")


def calibrate_from_images(image_dir, cols=9, rows=6, square_size_m=0.025, out_path=CALIB_PATH):
    """Compute intrinsics from checkerboard photos and save them as JSON."""
    # Board-frame 3D positions of the inner corners (all on the Z=0 plane).
    board = np.zeros((rows * cols, 3), np.float32)
    board[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_size_m
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)

    obj_points, img_points, size = [], [], None
    for file in sorted(Path(image_dir).iterdir()):
        if file.suffix.lower() not in IMAGE_EXTS:
            continue
        gray = cv2.imread(str(file), cv2.IMREAD_GRAYSCALE)  # applies EXIF rotation
        if gray is None:
            print(f"  skipped (unreadable): {file.name}")
            continue
        if size and gray.shape[::-1] != size:
            print(f"  skipped (different resolution/orientation): {file.name}")
            continue
        found, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if not found:
            print(f"  skipped (board not found): {file.name}")
            continue
        size = gray.shape[::-1]
        img_points.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), criteria))
        obj_points.append(board)

    if len(img_points) < 3:
        raise ValueError(f"Need at least 3 usable board photos, found {len(img_points)}")

    error, K, dist, _, _ = cv2.calibrateCamera(obj_points, img_points, size, None, None)
    result = {
        "camera_matrix": K.tolist(),
        "dist_coeffs": dist.ravel().tolist(),
        "image_size": list(size),
        "reprojection_error": float(error),
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(result, indent=2))
    print(f"Calibrated from {len(img_points)} photos, reprojection error {error:.3f} px")
    return result


def estimate_default_intrinsics(width, height):
    """Approximate pinhole camera: good enough to try the app before calibrating."""
    f = float(max(width, height))
    K = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]], dtype=np.float64)
    return K, np.zeros(5)


def load_intrinsics(path, width, height):
    """Return (K, dist) for a frame size, from the calibration file or the fallback."""
    path = Path(path)
    if not path.exists():
        print(f"WARNING: {path} not found, using approximate intrinsics.", file=sys.stderr)
        return estimate_default_intrinsics(width, height)

    data = json.loads(path.read_text())
    K = np.array(data["camera_matrix"], dtype=np.float64)
    calib_w, calib_h = data["image_size"]
    if (width, height) != (calib_w, calib_h):
        # Intrinsics scale with resolution, but not across a different aspect ratio or a rotation.
        if abs(width / height - calib_w / calib_h) > 0.01:
            print(
                f"WARNING: calibration is {calib_w}x{calib_h} but frame is {width}x{height}, "
                "using approximate intrinsics.",
                file=sys.stderr,
            )
            return estimate_default_intrinsics(width, height)
        K[:2] *= width / calib_w
    return K, np.array(data["dist_coeffs"], dtype=np.float64)
