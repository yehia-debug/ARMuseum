"""ArUco marker generation, detection and pose estimation."""

from pathlib import Path

import cv2
import numpy as np

DICTIONARY = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)

_params = cv2.aruco.DetectorParameters()
_params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX  # steadier poses
_detector = cv2.aruco.ArucoDetector(DICTIONARY, _params)


def generate_marker(path, marker_id=0, side_px=600):
    """Save a marker with a 1-module white quiet zone (a 4x4 marker is 6 modules wide)."""
    marker = cv2.aruco.generateImageMarker(DICTIONARY, marker_id, side_px)
    padded = cv2.copyMakeBorder(marker, *[side_px // 6] * 4, cv2.BORDER_CONSTANT, value=255)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), padded):
        raise OSError(f"Could not write {path}")


def detect_markers(image):
    """Return a list of (marker_id, corners_4x2), corners ordered TL, TR, BR, BL."""
    corners, ids, _ = _detector.detectMarkers(image)
    if ids is None:
        return []
    return [(int(i), c.reshape(4, 2)) for i, c in zip(ids.ravel(), corners, strict=True)]


def marker_object_points(size):
    """3D marker corners (Y up, Z out of the marker) in the order IPPE_SQUARE requires."""
    h = size / 2
    return np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)


def estimate_pose(corners, K, dist, size=0.10):
    """Return (rvec, tvec) of the marker in the camera frame, or None if solving fails."""
    ok, rvec, tvec = cv2.solvePnP(
        marker_object_points(size), corners, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
    )
    return (rvec, tvec) if ok else None


class PoseSmoother:
    """Exponential moving average of each marker's pose to reduce video jitter.

    shortcut: keyed by marker ID, so two copies of one marker in view would blend together.
    """

    def __init__(self, alpha=0.5):
        self.alpha = alpha  # 1.0 = no smoothing
        self._state = {}

    def update(self, marker_id, rvec, tvec):
        R = cv2.Rodrigues(rvec)[0]
        if marker_id in self._state:
            old_R, old_t = self._state[marker_id]
            tvec = self.alpha * tvec + (1 - self.alpha) * old_t
            # Averaging rvecs breaks near 180 degrees (a marker facing the camera), so blend
            # rotation matrices and snap the result back to the nearest true rotation.
            u, _, vt = np.linalg.svd(self.alpha * R + (1 - self.alpha) * old_R)
            R = u @ vt
        self._state[marker_id] = (R, tvec)
        return cv2.Rodrigues(R)[0], tvec

    def keep_only(self, marker_ids):
        """Forget markers that left the view so they do not glide in from an old pose."""
        self._state = {i: s for i, s in self._state.items() if i in marker_ids}
