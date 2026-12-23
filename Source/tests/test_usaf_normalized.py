from __future__ import annotations

import math

import numpy as np
import pytest

from imaging.roi import RoiData
from inspection.usaf_normalized import (
    center_band_profiles,
    detect_three_bar_levels,
    measure_references,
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
    detail = item.normalization_detail
    assert detail["white_roi_bounds"] == [130, 10, 169, 49]
    assert detail["black_roi_bounds"] == [130, 60, 169, 99]
    assert detail["white_pixel_count"] == 1600
    assert detail["black_pixel_count"] == 1600
    assert max(point["value"] for point in detail["peak_points"]) == 40000
    assert min(point["value"] for point in detail["valley_points"]) == 30000
    assert detail["selected_imax_point"]["value"] == 40000
    assert detail["selected_imin_point"]["value"] == 30000


def test_nonuniform_reference_is_reported_as_warning_without_aborting() -> None:
    image, rois = _sample()
    black_roi = rois[2]
    image[black_roi.y:black_roi.y + black_roi.height, black_roi.x:black_roi.x + 20] = 10000
    image[black_roi.y:black_roi.y + black_roi.height, black_roi.x + 20:black_roi.x + black_roi.width] = 30000

    reference = measure_references(image, rois[1], black_roi)

    assert reference.black_std / reference.black_mean > 0.10
    assert reference.quality_warnings
    assert "Black" in reference.quality_warnings[0]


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
    assert "pixel(X=" in text
    assert "White ROI (inclusive)" in text
    assert "Black ROI (inclusive)" in text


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


def test_reported_levels_are_exact_samples_at_detected_positions() -> None:
    profile = np.asarray(
        [29400, 30898, 35388, 45248, 51612, 48158, 41520, 43386,
         51410, 53592, 46938, 41508, 46034, 52794, 51394, 42506, 36370],
        dtype=np.float64,
    )

    detail = detect_three_bar_levels(profile)

    assert detail["peak_indices"] == [4, 9, 13]
    assert detail["peak_values"] == [51612.0, 53592.0, 52794.0]
    assert detail["valley_indices"] == [6, 11]
    assert detail["valley_values"] == [41520.0, 41508.0]
    assert detail["bright_level"] == 53592.0
    assert detail["dark_level"] == 41508.0
    assert detail["level_sampling"] == "BAND_MAX_AT_PEAK_BAND_MIN_AT_VALLEY"


def test_band_width_uses_max_for_peaks_and_min_for_valleys() -> None:
    base = np.asarray(
        [29400, 30898, 35388, 45248, 51612, 48158, 41520, 43386,
         51410, 53592, 46938, 41508, 46034, 52794, 51394, 42506, 36370],
        dtype=np.float64,
    )
    band = np.vstack((base - 500, base, base + 700))

    detection, peak_envelope, valley_envelope, _ = center_band_profiles(
        band, "V", 3
    )
    detail = detect_three_bar_levels(
        detection, peak_envelope, valley_envelope
    )

    assert detail["peak_values"] == [52312.0, 54292.0, 53494.0]
    assert detail["valley_values"] == [41020.0, 41008.0]
    assert detail["bright_level"] == 54292.0
    assert detail["dark_level"] == 41008.0
    assert detail["level_sampling"] == "BAND_MAX_AT_PEAK_BAND_MIN_AT_VALLEY"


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
