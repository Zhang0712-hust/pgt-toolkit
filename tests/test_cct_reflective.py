import math

import cv2
import numpy as np
import pytest

from targets.bt_decoder import BTDecoder
from targets.cct import CCTDecoder
from targets.target_data import TargetData, TargetDataUtils


def test_round_contour_with_rough_edge_is_rechecked():
    angles = np.linspace(0, 2 * np.pi, 720, endpoint=False)
    radii = 55 + 0.4 * np.sin(160 * angles)
    contour = np.rint(
        np.column_stack((radii * np.cos(angles), radii * np.sin(angles))) + 60
    ).astype(np.int32)
    notched = contour.copy()
    notched[:50] = 60 + 0.8 * (notched[:50] - 60)
    limits = (63, 600, 314, 15000, 0.8)

    assert not BTDecoder._filter_contours_by_size_and_circularity([contour], *limits)
    result = BTDecoder._filter_contours_by_size_and_circularity(
        [contour, notched], *limits, simplify_rough_edges=True
    )
    assert len(result) == 1 and result[0] is contour


def test_same_cct_id_is_only_merged_at_the_same_physical_center():
    def target(center, diameter, mode):
        return TargetData(
            None, "CCT_15bit_white", 29, 1005, "ellipse",
            (center, (diameter, diameter), 0), mode, None,
        )

    original = target((100, 100), 50, "adaptive")
    halo = target((102, 101), 55, "adaptive")
    neighbor = target((160, 100), 50, "otsu")

    result = TargetDataUtils.join_targets([original], [halo, neighbor])

    assert result == [original, neighbor]
    assert original.image_threshold_modes == ["adaptive", "adaptive"]


@pytest.mark.parametrize("color", ["white", "black"])
def test_grayscale_refinement_recovers_a_tilted_center_ellipse(color):
    background, foreground = (15, 240) if color == "white" else (240, 15)
    image = np.full((180, 180), background, dtype=np.uint8)
    expected = ((90.0, 85.0), (64.0, 78.0), 25.0)
    cv2.ellipse(image, expected, foreground, -1, cv2.LINE_AA)
    initial = ((94.0, 82.0), (70.0, 84.0), 25.0)
    decoder = CCTDecoder()
    decoder.target_color = color

    center, axes, angle = decoder._refine_center_ellipse(image, initial)

    assert math.dist(center, expected[0]) < 0.5
    assert axes == pytest.approx(expected[1], abs=2)
    assert angle == pytest.approx(expected[2], abs=3)
    assert decoder._refine_center_ellipse(np.full_like(image, background), initial) == initial
