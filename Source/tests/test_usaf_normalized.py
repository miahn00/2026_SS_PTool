from __future__ import annotations

import math

import numpy as np
import pytest

from imaging.roi import RoiData
from inspection.usaf_normalized import (
    detect_three_bar_levels,
    measure_rois_usaf_normalized,
    normalized_calculation_text,
)


def _sample() -> tuple[np.ndarray, list[RoiData]]:
    image = np.full((120, 240), 30000, dtype=np.uint16)
    for left in (20, 45, 70):
        image[20:70, left:left + 10] = 40000
    image[10:50, 130:170] = 50000
    image[60:100, 130:170] = 20000
    rois = [
        RoiData(1, "ROI 1", 10, 20, 80, 50, roi_role="PATTERN"),
        RoiData(2, "White Reference", 130, 10, 40, 40, include_in_judgment=False, roi_role="WHITE_REFERENCE"),
        RoiData(3, "Black Reference", 130, 60, 40, 40, include_in_judgment=False, roi_role="BLACK_REFERENCE"),
    ]
    return image, rois


def test_normalized_three_bar_uses_separate_references() -> None:
    image, rois = _sample()
    result = measure_rois_usaf_normalized(
        image, rois, reference_frequency_lpmm=4.0, target_mtf_percent=20.0,
        pixel_pitch_x_um=10.0, pixel_pitch_y_um=10.0, magnification=1.0,
        pattern_frequency_tolerance_percent=10.0, band_width=5,
    )
    item = result.roi_results[0]
    assert item.status == "PASS"
    assert item.normalization_detail is not None
    assert item.normalization_detail["reference_ctf"] == pytest.approx(3 / 7)
    assert item.normalization_detail["raw_ctf"] == pytest.approx(1 / 7)
    assert item.measurement is not None
    assert item.measurement.mtf_at_detected_frequency_percent == pytest.approx(
        math.pi / 4 * (1 / 3) * 100, rel=0.03
    )


def test_normalized_calculation_text_records_formula() -> None:
    image, rois = _sample()
    result = measure_rois_usaf_normalized(
        image, rois, reference_frequency_lpmm=4.0, target_mtf_percent=0.0,
        pixel_pitch_x_um=10.0, pixel_pitch_y_um=10.0, magnification=1.0,
        pattern_frequency_tolerance_percent=10.0,
    )
    text = normalized_calculation_text(result)
    assert "CTF0" in text
    assert "CTF_raw" in text
    assert "CTF_norm" in text
    assert "+ CTF(3f)/3 - CTF(5f)/5" in text


@pytest.mark.parametrize(
    ("profile", "expected_peaks"),
    [
        (
            [32344, 34290, 40562, 47100, 43950, 43450, 49938,
             48260, 43462, 47832, 47760, 39864, 35732, 33932],
            [3, 6, 9],
        ),
        (
            [36060, 40314, 47144, 45610, 43584, 48244, 47850,
             43748, 46086, 47558, 40856, 35182, 32202],
            [2, 5, 9],
        ),
    ],
)
def test_small_target_adapts_smoothing_to_preserve_faint_three_bars(
    profile: list[int], expected_peaks: list[int]
) -> None:
    detail = detect_three_bar_levels(np.asarray(profile, dtype=np.float64))

    assert detail["smoothing_kernel_pixels"] == 1
    assert detail["peak_indices"] == expected_peaks
    assert len(detail["valley_indices"]) == 2
    assert detail["bright_level"] == max(detail["peak_values"])
    assert detail["dark_level"] == min(detail["valley_values"])
    assert detail["level_selection"] == "MAX_PEAK_MIN_VALLEY"


def test_large_target_uses_scaled_noise_smoothing() -> None:
    x = np.arange(121, dtype=np.float64)
    profile = 30000 + 8000 * (
        np.exp(-((x - 25) / 5) ** 2)
        + np.exp(-((x - 60) / 5) ** 2)
        + np.exp(-((x - 95) / 5) ** 2)
    )

    detail = detect_three_bar_levels(profile)

    assert detail["smoothing_kernel_pixels"] == 3
    assert len(detail["peak_indices"]) == 3


def test_calculation_text_records_max_peak_and_min_valley_selection() -> None:
    image, rois = _sample()
    result = measure_rois_usaf_normalized(
        image, rois, reference_frequency_lpmm=4.0, target_mtf_percent=0.0,
        pixel_pitch_x_um=10.0, pixel_pitch_y_um=10.0, magnification=1.0,
        pattern_frequency_tolerance_percent=10.0,
    )

    text = normalized_calculation_text(result)

    assert "I_max = max(" in text
    assert "I_min = min(" in text
