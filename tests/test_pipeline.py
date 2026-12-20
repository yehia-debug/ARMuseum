import cv2
import numpy as np
import pytest

from src import calibration, cli, marker, overlay

SIZE = 0.10
K, DIST = calibration.estimate_default_intrinsics(1280, 720)


@pytest.fixture
def marker_img(tmp_path):
    path = tmp_path / "marker_0.png"
    marker.generate_marker(path, 0)
    return cv2.imread(str(path))


@pytest.fixture
def view(marker_img):
    """A synthetic perspective photo with its ground-truth pose."""
    rvec, tvec = cli.demo_pose()
    return cli.render_marker_view(marker_img, SIZE, rvec, tvec, K), rvec, tvec


def test_marker_has_quiet_zone_and_is_detected(marker_img):
    assert marker_img.shape[:2] == (800, 800)
    assert (marker_img[:100] == 255).all() and (marker_img[:, -100:] == 255).all()
    assert [marker_id for marker_id, _ in marker.detect_markers(marker_img)] == [0]


@pytest.mark.parametrize("angles", [(-30, 20, 5), (0, 0, 0), (25, -35, 40)])
def test_pose_recovery(marker_img, angles):
    rvec, tvec = cli.demo_pose(*angles)
    frame = cli.render_marker_view(marker_img, SIZE, rvec, tvec, K)
    [(marker_id, corners)] = marker.detect_markers(frame)
    est_rvec, est_tvec = marker.estimate_pose(corners, K, DIST, SIZE)

    assert marker_id == 0
    assert np.linalg.norm(est_tvec - tvec) < 0.01  # metres
    delta = cv2.Rodrigues(est_rvec)[0] @ cv2.Rodrigues(rvec)[0].T
    assert np.degrees(np.linalg.norm(cv2.Rodrigues(delta)[0])) < 4


def test_card_quad_sits_above_marker_and_inside_frame(view):
    frame = view[0]
    out, [(_, corners, _, _, quad)] = cli.annotate(frame, K, DIST, overlay.DEFAULT_EXHIBITS, SIZE)

    assert (quad >= 0).all()
    assert (quad[:, 0] < 1280).all() and (quad[:, 1] < 720).all()
    assert quad[:, 1].max() < corners[:, 1].min()  # does not cover the marker
    assert not np.array_equal(out, frame)
    assert [d[0] for d in marker.detect_markers(out)] == [0]


def test_card_behind_camera_is_skipped():
    rvec, tvec = cli.demo_pose()
    assert overlay.project_card((300, 600), rvec, -tvec, K, DIST, SIZE) is None


def test_multi_id_lookup(view, monkeypatch):
    frame, rvec, tvec = view
    rendered = []
    monkeypatch.setattr(overlay, "render_card", lambda info: (
        rendered.append(info["title"]) or np.zeros((100, 600, 4), np.uint8)))
    exhibits = {"0": {"title": "A"}, "7": {"title": "B"}}

    for marker_id in (0, 7):
        overlay.draw_overlay(frame, marker_id, rvec, tvec, K, DIST, exhibits)
    assert rendered == ["A", "B"]

    _, quad = overlay.draw_overlay(frame, 3, rvec, tvec, K, DIST, exhibits)  # unknown ID
    assert rendered == ["A", "B"] and quad is not None


def test_missing_calibration_falls_back(tmp_path, capsys):
    matrix, dist = calibration.load_intrinsics(tmp_path / "none.json", 640, 480)
    assert matrix[0, 0] == 640 and matrix[0, 2] == 320 and matrix[1, 2] == 240
    assert not dist.any()
    assert "WARNING" in capsys.readouterr().err


def test_calibration_recovers_focal_length_and_rescales(tmp_path):
    board_path = tmp_path / "board.png"
    calibration.generate_checkerboard(board_path)
    board = cv2.imread(str(board_path), cv2.IMREAD_GRAYSCALE)
    h, w = board.shape
    corners_3d = np.array([[0, 0, 0], [w, 0, 0], [w, h, 0], [0, h, 0]], np.float64) - [
        w / 2, h / 2, 0]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    photos = tmp_path / "photos"
    photos.mkdir()
    for i, angles in enumerate([(0, 0, 0), (30, 0, 0), (-30, 0, 5), (0, 30, 0), (0, -30, -5),
                                (20, 20, 10)]):
        rvec = np.radians(np.array(angles, np.float64))
        dst, _ = cv2.projectPoints(corners_3d * 0.0003, rvec, np.array([0, 0, 0.5]), K, DIST)
        H = cv2.getPerspectiveTransform(src, dst.reshape(4, 2).astype(np.float32))
        photo = cv2.warpPerspective(board, H, (1280, 720), borderValue=128)
        cv2.imwrite(str(photos / f"{i}.png"), photo)

    out = tmp_path / "calib.json"
    result = calibration.calibrate_from_images(photos, out_path=out)
    assert result["reprojection_error"] < 0.5
    assert result["camera_matrix"][0][0] == pytest.approx(1280, rel=0.03)

    half, _ = calibration.load_intrinsics(out, 640, 360)
    assert half[0, 0] == pytest.approx(result["camera_matrix"][0][0] / 2)


def test_smoother_handles_rvec_wraparound():
    """rvec +179 deg and -179 deg are nearly the same rotation; their average must be too."""
    smoother = marker.PoseSmoother(alpha=0.5)
    tvec = np.zeros((3, 1))
    smoother.update(0, np.array([[np.radians(179)], [0], [0]]), tvec)
    rvec, _ = smoother.update(0, np.array([[np.radians(-179)], [0], [0]]), tvec)
    assert np.degrees(np.linalg.norm(rvec)) == pytest.approx(180, abs=0.1)
