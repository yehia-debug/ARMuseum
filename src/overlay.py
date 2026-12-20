"""Exhibit registry and the marker-anchored 2D info card."""

import json
from pathlib import Path

import cv2
import numpy as np

# Written to data/raw/exhibits.json on first run. Add more exhibits there, keyed by marker ID.
DEFAULT_EXHIBITS = {
    "0": {
        "title": "Exhibit #01: Campus Hall",
        "subtitle": "MSA Demo Marker (ID 0)",
        "facts": [
            "Starting point of the campus exhibit tour.",
            "Card is anchored with solvePnP, no neural networks.",
            "Edit data/raw/exhibits.json to change this text.",
        ],
    }
}

CARD_W = 600
FONT = cv2.FONT_HERSHEY_DUPLEX  # ASCII only: other characters render as "?"
BG, WHITE, GREY, ACCENT = (40, 30, 24), (255, 255, 255), (200, 190, 180), (0, 170, 255)  # BGR


def load_exhibits(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _wrap(text, scale, max_width):
    """Greedy word wrap measured in pixels."""
    lines = [""]
    for word in text.split():
        candidate = f"{lines[-1]} {word}".strip()
        if lines[-1] and cv2.getTextSize(candidate, FONT, scale, 1)[0][0] > max_width:
            lines.append(word)
        else:
            lines[-1] = candidate
    return lines


def _rounded_mask(width, height, radius):
    mask = np.zeros((height, width), np.uint8)
    cv2.rectangle(mask, (radius, 0), (width - 1 - radius, height - 1), 255, -1)
    cv2.rectangle(mask, (0, radius), (width - 1, height - 1 - radius), 255, -1)
    for x in (radius, width - 1 - radius):
        for y in (radius, height - 1 - radius):
            cv2.circle(mask, (x, y), radius, 255, -1)
    return mask


def render_card(info):
    """Render an exhibit entry as a BGRA card; height grows with the text."""
    # Each row is (text, font scale, colour, x, line height, bullet).
    rows = [(t, 1.1, WHITE, 30, 46, False) for t in _wrap(info["title"], 1.1, CARD_W - 60)]
    rows += [(t, 0.7, ACCENT, 30, 34, False) for t in _wrap(info["subtitle"], 0.7, CARD_W - 60)]
    divider_at = len(rows)
    for fact in info["facts"]:
        for i, line in enumerate(_wrap(fact, 0.7, CARD_W - 90)):
            rows.append((line, 0.7, GREY, 60, 34, i == 0))

    height = 14 + 20 + sum(r[4] for r in rows) + 24 + 20
    card = np.full((height, CARD_W, 3), BG, np.uint8)
    card[:14] = ACCENT
    y = 14 + 10
    for index, (text, scale, colour, x, step, bullet) in enumerate(rows):
        if index == divider_at:
            cv2.line(card, (30, y + 12), (CARD_W - 30, y + 12), GREY, 1, cv2.LINE_AA)
            y += 24
        y += step
        cv2.putText(card, text, (x, y - 8), FONT, scale, colour, 1, cv2.LINE_AA)
        if bullet:
            cv2.circle(card, (40, y - 16), 5, ACCENT, -1, cv2.LINE_AA)

    alpha = (_rounded_mask(CARD_W, height, 24) * 0.93).astype(np.uint8)
    return np.dstack([card, alpha])


def render_unknown_badge(marker_id):
    text = f"Unknown Marker ID: {marker_id}"
    card = np.full((90, CARD_W, 3), BG, np.uint8)
    card[:10] = ACCENT
    cv2.putText(card, text, (30, 62), FONT, 1.0, WHITE, 1, cv2.LINE_AA)
    return np.dstack([card, _rounded_mask(CARD_W, 90, 24)])


def card_corners_3d(card_shape, marker_size):
    """Card corners (TL, TR, BR, BL) on the marker plane, floating just above the marker."""
    width = 2.0 * marker_size
    height = width * card_shape[0] / card_shape[1]
    bottom = 0.75 * marker_size  # half the marker plus a gap that clears the quiet zone
    x, top = width / 2, bottom + height
    return np.array([[-x, top, 0], [x, top, 0], [x, bottom, 0], [-x, bottom, 0]], np.float64)


def project_card(card_shape, rvec, tvec, K, dist, marker_size):
    """Return the card's 4x2 image quad, or None if any corner is behind the camera."""
    corners = card_corners_3d(card_shape, marker_size)
    depth = (cv2.Rodrigues(rvec)[0] @ corners.T + tvec.reshape(3, 1))[2]
    if depth.min() <= 0:
        return None
    quad, _ = cv2.projectPoints(corners, rvec, tvec, K, dist)
    return quad.reshape(4, 2).astype(np.float32)


def warp_onto(frame, card, quad):
    """Perspective-warp a BGRA card into `quad` and alpha-blend it over a BGR frame."""
    h, w = card.shape[:2]
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    H = cv2.getPerspectiveTransform(src, quad)
    warped = cv2.warpPerspective(card, H, (frame.shape[1], frame.shape[0]))
    alpha = warped[:, :, 3:] / 255.0
    return (frame * (1 - alpha) + warped[:, :, :3] * alpha).astype(np.uint8)


def draw_overlay(frame, marker_id, rvec, tvec, K, dist, exhibits, marker_size=0.10, axes=False):
    """Draw the card for one marker. Returns (new_frame, projected_quad_or_None)."""
    info = exhibits.get(str(marker_id))
    card = render_card(info) if info else render_unknown_badge(marker_id)
    quad = project_card(card.shape, rvec, tvec, K, dist, marker_size)
    out = frame.copy() if quad is None else warp_onto(frame, card, quad)
    if axes:
        cv2.drawFrameAxes(out, K, dist, rvec, tvec, marker_size * 0.6)
    return out, quad
