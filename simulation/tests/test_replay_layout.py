"""Exercise the replay overlay on synthetic frames without a renderer."""
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from humanego_sim import replay


@pytest.mark.parametrize("sides", [("left", "right"), ("left",), ("right",)])
@pytest.mark.parametrize("width", [960, 320])
def test_policy_insets_flank_centered_timestamp(monkeypatch, sides, width):
    frame = np.zeros((width * 3 // 4, width, 3), dtype=np.uint8)
    colors = {"left": (80, 0, 0), "right": (0, 80, 0)}
    images = {side: np.zeros((12, 16, 3), dtype=np.uint8) for side in sides}
    for side, image in images.items():
        image[:, :8] = colors[side]
    put = Mock(wraps=replay._put)
    monkeypatch.setattr(replay, "_put", put)

    replay._draw_policy_overlay(frame, images, 12.3)

    tw = width // 3
    th = int(tw * 3 / 4)
    right_x = width - tw - 8
    for side, x in (("left", 8), ("right", right_x)):
        if side in sides:
            # Sample below the label, away from the border and resize transition.
            left_pixel = tuple(frame[8 + th // 2, x + tw // 4])
            right_pixel = tuple(frame[8 + th // 2, x + 3 * tw // 4])
            expected = (colors[side], (0, 0, 0))
            assert (left_pixel, right_pixel) == (expected[::-1] if side == "left" else expected)
            assert tuple(frame[8, x]) == (255, 255, 255)
            assert tuple(frame[8 + th, x + tw]) == (255, 255, 255)
        else:
            assert not frame[:9 + th, x:x + tw + 1].any()

    labels = {"left": "policy input (left)", "right": "policy input (right)"}
    assert [call.args[1] for call in put.call_args_list[:-1]] == [labels[side] for side in sides]
    _, timestamp, (x, y), scale = put.call_args.args
    assert timestamp == "t =  12.3 s"
    assert y == 28
    thickness = put.call_args.kwargs["thick"]
    assert thickness == 2
    if width == 960:
        assert scale == 0.7
    (text_width, _), _ = cv2.getTextSize(timestamp, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)
    assert x == (width - text_width) // 2
    assert 8 + tw < x < x + text_width < right_x
    assert frame[:29, 9 + tw:right_x].any()
