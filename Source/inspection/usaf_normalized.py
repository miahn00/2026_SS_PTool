"""USAF three-bar measurement using separate white and black references."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from numpy.typing import NDArray
from scipy.signal import find_peaks

from imaging.roi import RoiData
from .mtf import MtfMeasurementResult
from .mtf_batch import BatchMtfResult, RoiMtfResult
from .roi_analysis import analyze_roi, extract_roi


@dataclass(slots=True, frozen=True)
class UsafReferenceResult:
    white_mean: float
    white_std: float
    black_mean: float
    black_std: float
    reference_ctf: float
    quality_warnings: tuple[str, ...] = ()


def _gray(image: NDArray[np.generic]) -> NDArray[np.float64]:
    if image.ndim == 2:
        return image.astype(np.float64)
    return image[..., :3].astype(np.float64).mean(axis=2)


def measure_references(
    image: NDArray[np.generic], white_roi: RoiData, black_roi: RoiData
) -> UsafReferenceResult:
    white = _gray(extract_roi(image, white_roi))
    black = _gray(extract_roi(image, black_roi))
    white_mean, black_mean = float(white.mean()), float(black.mean())
    white_std, black_std = float(white.std()), float(black.std())
    if white_mean <= black_mean:
        raise ValueError("White 기준 밝기는 Black 기준 밝기보다 커야 합니다.")
    reference_ctf = (white_mean - black_mean) / (white_mean + black_mean)
    if reference_ctf < 0.02:
        raise ValueError("White/Black 기준 대비가 너무 낮아 정규화할 수 없습니다.")
    quality_warnings: list[str] = []
    for name, mean, std in (("White", white_mean, white_std), ("Black", black_mean, black_std)):
        if mean > 0 and std / mean > 0.10:
            quality_warnings.append(
                f"{name} 기준 ROI 균일도 주의 (CV {std / mean * 100:.1f}%, 권장 10% 이하)"
            )
    return UsafReferenceResult(
        white_mean,
        white_std,
        black_mean,
        black_std,
        reference_ctf,
        tuple(quality_warnings),
    )


def center_band_profile(
    roi_image: NDArray[np.generic], direction: str, band_width: int
) -> tuple[NDArray[np.float64], tuple[int, int]]:
    profile, _, _, band = center_band_profiles(roi_image, direction, band_width)
    return profile, band


def center_band_profiles(
    roi_image: NDArray[np.generic], direction: str, band_width: int
) -> tuple[
    NDArray[np.float64], NDArray[np.float64], NDArray[np.float64], tuple[int, int]
]:
    """Return detection mean plus per-position MAX/MIN band envelopes."""
    gray = _gray(roi_image)
    band_width = max(1, int(band_width))
    if direction == "V":
        start = max(0, (gray.shape[0] - band_width) // 2)
        end = min(gray.shape[0], start + band_width)
        band_pixels = gray[start:end, :]
        profile = np.mean(band_pixels, axis=0)
        peak_profile = np.max(band_pixels, axis=0)
        valley_profile = np.min(band_pixels, axis=0)
    else:
        start = max(0, (gray.shape[1] - band_width) // 2)
        end = min(gray.shape[1], start + band_width)
        band_pixels = gray[:, start:end]
        profile = np.mean(band_pixels, axis=1)
        peak_profile = np.max(band_pixels, axis=1)
        valley_profile = np.min(band_pixels, axis=1)
    return (
        np.asarray(profile, dtype=np.float64),
        np.asarray(peak_profile, dtype=np.float64),
        np.asarray(valley_profile, dtype=np.float64),
        (start, end),
    )


def detect_three_bar_levels(
    profile: NDArray[np.generic],
    peak_profile: NDArray[np.generic] | None = None,
    valley_profile: NDArray[np.generic] | None = None,
) -> dict:
    values = np.asarray(profile, dtype=np.float64)
    peak_source = (
        values if peak_profile is None
        else np.asarray(peak_profile, dtype=np.float64)
    )
    valley_source = (
        values if valley_profile is None
        else np.asarray(valley_profile, dtype=np.float64)
    )
    if peak_source.shape != values.shape or valley_source.shape != values.shape:
        raise ValueError("3-Bar MAX/MIN 프로파일 크기가 일치하지 않습니다.")
    if values.size < 12:
        raise ValueError("3-Bar 중심 프로파일은 최소 12픽셀이 필요합니다.")
    # Scale smoothing with the sampled target size.  A fixed minimum of three
    # pixels merges the three peaks of small USAF targets (typically only
    # 12-20 samples long), while larger targets still benefit from smoothing.
    kernel_size = max(1, int(round(values.size / 40)))
    if kernel_size % 2 == 0:
        kernel_size += 1
    smooth = np.convolve(values, np.ones(kernel_size) / kernel_size, mode="same")
    span = float(np.percentile(smooth, 95) - np.percentile(smooth, 5))
    if span <= np.finfo(float).eps:
        raise ValueError("3-Bar 프로파일 대비가 없습니다.")
    peaks, _ = find_peaks(
        smooth, distance=max(2, values.size // 12), prominence=span * 0.04
    )
    if peaks.size < 3:
        raise ValueError("밝은 3-Bar 봉우리를 검출하지 못했습니다.")
    best = None
    for index in range(peaks.size - 2):
        selected = peaks[index:index + 3]
        gaps = np.diff(selected).astype(np.float64)
        if gaps.min() <= 0 or gaps.max() / gaps.min() > 1.8:
            continue
        valleys = np.asarray(
            [left + np.argmin(smooth[left:right + 1]) for left, right in zip(selected[:-1], selected[1:])],
            dtype=int,
        )
        score = float(np.mean(smooth[selected]) - np.mean(smooth[valleys]))
        if best is None or score > best[0]:
            best = (score, selected.copy(), valleys)
    if best is None:
        raise ValueError("3-Bar 봉우리·골의 주기와 순서가 유효하지 않습니다.")
    _, peak_indices, valley_indices = best
    peak_values = np.array([float(peak_source[int(i)]) for i in peak_indices])
    valley_values = np.array([float(valley_source[int(i)]) for i in valley_indices])
    # Use the strongest bright peak and deepest intervening valley as the
    # requested maximum/minimum 3-bar contrast pair.  Keep every sampled value
    # in the detail payload so the selected pair remains auditable.
    bright, dark = float(peak_values.max()), float(valley_values.min())
    if bright <= dark:
        raise ValueError("검출된 밝은 봉우리 값이 어두운 골보다 크지 않습니다.")
    return {
        "peak_indices": peak_indices.tolist(), "peak_values": peak_values.tolist(),
        "valley_indices": valley_indices.tolist(), "valley_values": valley_values.tolist(),
        "bright_level": bright, "dark_level": dark,
        "bright_peak_mean": float(peak_values.mean()),
        "dark_valley_mean": float(valley_values.mean()),
        "level_selection": "MAX_PEAK_MIN_VALLEY",
        "level_sampling": "BAND_MAX_AT_PEAK_BAND_MIN_AT_VALLEY",
        "detection_profile": values.tolist(),
        "peak_envelope": peak_source.tolist(),
        "valley_envelope": valley_source.tolist(),
        "mean_peak_spacing_pixels": float(np.diff(peak_indices).mean()),
        "smoothing_kernel_pixels": kernel_size,
    }


def _level_points(
    roi_image: NDArray[np.generic],
    roi: RoiData,
    direction: str,
    band: tuple[int, int],
    indices: list[int],
    *,
    maximum: bool,
) -> list[dict[str, int | float]]:
    """Map detected profile positions to auditable source-image pixels."""
    gray = _gray(roi_image)
    start, end = band
    points: list[dict[str, int | float]] = []
    for profile_index in indices:
        if direction == "V":
            samples = gray[start:end, profile_index]
            offset = int(np.argmax(samples) if maximum else np.argmin(samples))
            local_x, local_y = int(profile_index), start + offset
        else:
            samples = gray[profile_index, start:end]
            offset = int(np.argmax(samples) if maximum else np.argmin(samples))
            local_x, local_y = start + offset, int(profile_index)
        points.append({
            "profile_index": int(profile_index),
            "x": roi.x + local_x,
            "y": roi.y + local_y,
            "value": float(gray[local_y, local_x]),
        })
    return points


def measure_rois_usaf_normalized(
    image: NDArray[np.generic], rois: list[RoiData], *,
    reference_frequency_lpmm: float, target_mtf_percent: float,
    pixel_pitch_x_um: float, pixel_pitch_y_um: float, magnification: float,
    pattern_frequency_tolerance_percent: float, band_width: int = 5,
) -> BatchMtfResult:
    patterns = [r for r in rois if r.roi_role == "PATTERN"]
    whites = [r for r in rois if r.roi_role == "WHITE_REFERENCE"]
    blacks = [r for r in rois if r.roi_role == "BLACK_REFERENCE"]
    if not patterns or len(patterns) > 5:
        raise ValueError("Pattern ROI는 1~5개가 필요합니다.")
    if len(whites) != 1 or len(blacks) != 1:
        raise ValueError("White 기준 ROI와 Black 기준 ROI를 각각 1개 지정해야 합니다.")
    reference = measure_references(image, whites[0], blacks[0])
    results: list[RoiMtfResult] = []
    for roi in sorted(patterns, key=lambda value: value.number):
        try:
            analysis = analyze_roi(image, roi)
            if analysis.status != "READY":
                raise ValueError(analysis.message)
            direction = roi.direction if roi.direction in {"H", "V"} else analysis.detected_direction
            roi_image = extract_roi(image, roi)
            profile, peak_profile, valley_profile, band = center_band_profiles(
                roi_image, direction, band_width
            )
            detail = detect_three_bar_levels(profile, peak_profile, valley_profile)
            peak_points = _level_points(
                roi_image, roi, direction, band, detail["peak_indices"], maximum=True
            )
            valley_points = _level_points(
                roi_image, roi, direction, band, detail["valley_indices"], maximum=False
            )
            bright, dark = detail["bright_level"], detail["dark_level"]
            raw_ctf = (bright - dark) / (bright + dark)
            normalized_ctf = raw_ctf / reference.reference_ctf
            if not 0 <= normalized_ctf <= 1.0:
                raise ValueError(f"정규화 CTF가 유효 범위를 벗어났습니다 ({normalized_ctf * 100:.2f}%).")
            spacing = detail["mean_peak_spacing_pixels"]
            cycles_per_pixel = 1.0 / spacing
            pitch = pixel_pitch_x_um if direction == "V" else pixel_pitch_y_um
            detected = cycles_per_pixel * 1000.0 / pitch * magnification
            error = (detected-reference_frequency_lpmm) / reference_frequency_lpmm * 100.0
            pattern_status = "MATCH" if abs(error) <= pattern_frequency_tolerance_percent else "MISMATCH"
            mtf = math.pi / 4.0 * normalized_ctf * 100.0
            status = "OUT_OF_RANGE" if pattern_status != "MATCH" else ("PASS" if mtf >= target_mtf_percent else "FAIL")
            measurement = MtfMeasurementResult(
                status, "정규화 3-Bar 측정 완료", detected, reference_frequency_lpmm,
                error, pattern_status, cycles_per_pixel, spacing, bright, dark,
                raw_ctf, normalized_ctf * 100.0, mtf,
                mtf if pattern_status == "MATCH" else None, target_mtf_percent,
                (detected, detected), 1.0,
            )
            detail.update({
                "method": "CENTER_BAND_3BAR_NORMALIZED", "band_width_pixels": int(band_width),
                "band_range": list(band), "raw_ctf": raw_ctf,
                "reference_ctf": reference.reference_ctf, "normalized_ctf": normalized_ctf,
                "estimated_mtf": mtf / 100.0, "white_reference": reference.white_mean,
                "white_std": reference.white_std, "black_reference": reference.black_mean,
                "black_std": reference.black_std,
                "white_cv_percent": reference.white_std / reference.white_mean * 100.0,
                "black_cv_percent": reference.black_std / reference.black_mean * 100.0,
                "reference_quality_warnings": list(reference.quality_warnings),
                "peak_points": peak_points,
                "valley_points": valley_points,
                "selected_imax_point": max(peak_points, key=lambda point: point["value"]),
                "selected_imin_point": min(valley_points, key=lambda point: point["value"]),
                "pattern_roi_bounds": [roi.x, roi.y, roi.x + roi.width - 1, roi.y + roi.height - 1],
                "white_roi_bounds": [whites[0].x, whites[0].y, whites[0].x + whites[0].width - 1, whites[0].y + whites[0].height - 1],
                "black_roi_bounds": [blacks[0].x, blacks[0].y, blacks[0].x + blacks[0].width - 1, blacks[0].y + blacks[0].height - 1],
                "white_pixel_count": whites[0].width * whites[0].height,
                "black_pixel_count": blacks[0].width * blacks[0].height,
                "harmonic_assumption": "CTF(3f), CTF(5f), ... = 0",
            })
            results.append(RoiMtfResult(
                roi.number, roi.name, roi.include_in_judgment, status,
                "3-Bar 중심 밴드 정규화 측정", direction,
                analysis.direction_confidence, reference_frequency_lpmm,
                measurement, roi.usaf_group, roi.usaf_element, profile, detail,
            ))
        except ValueError as exc:
            results.append(RoiMtfResult(
                roi.number, roi.name, roi.include_in_judgment, "INVALID", str(exc), "Unknown", 0.0
            ))
    judged = [item for item in results if item.included_in_judgment]
    if any(item.status == "INVALID" for item in judged):
        overall, message = "INVALID", "분석할 수 없는 정규화 USAF ROI가 있습니다."
    elif any(item.status == "OUT_OF_RANGE" for item in judged):
        overall, message = "OUT_OF_RANGE", "패턴 주파수 허용범위를 벗어난 ROI가 있습니다."
    elif any(item.status == "FAIL" for item in judged):
        overall, message = "FAIL", "목표 MTF에 미달한 ROI가 있습니다."
    else:
        overall, message = "PASS", "모든 Pattern ROI가 목표를 만족합니다."
    return BatchMtfResult(overall, message, tuple(results))


def normalized_calculation_text(result: BatchMtfResult) -> str:
    lines = ["SS Optical Performance Tool V1.1.0", "USAF 3-Bar Normalized Calculation", ""]
    for item in result.roi_results:
        lines.append(f"ROI {item.roi_number}: {item.status}")
        detail = item.normalization_detail
        if not detail:
            lines.extend([f"Reason: {item.message}", ""])
            continue
        peaks, valleys = detail["peak_values"], detail["valley_values"]
        lines.append(
            f"Pattern ROI bounds (inclusive): X={detail['pattern_roi_bounds'][0]}..{detail['pattern_roi_bounds'][2]}, "
            f"Y={detail['pattern_roi_bounds'][1]}..{detail['pattern_roi_bounds'][3]}"
        )
        lines.append(f"Band width: {detail['band_width_pixels']} px | Direction: {item.detected_direction}")
        for index, point in enumerate(detail["peak_points"], 1):
            lines.append(
                f"Peak {index}: profile[{point['profile_index']}] -> "
                f"pixel(X={point['x']}, Y={point['y']}) = {point['value']:,.5f}"
            )
        for index, point in enumerate(detail["valley_points"], 1):
            lines.append(
                f"Valley {index}: profile[{point['profile_index']}] -> "
                f"pixel(X={point['x']}, Y={point['y']}) = {point['value']:,.5f}"
            )
        lines.append("Bright peaks: " + ", ".join(f"{v:,.3f}" for v in peaks))
        lines.append("Dark valleys: " + ", ".join(f"{v:,.3f}" for v in valleys))
        lines.append(f"I_max = max({', '.join(f'{v:,.3f}' for v in peaks)}) = {detail['bright_level']:,.5f}")
        lines.append(f"I_min = min({', '.join(f'{v:,.3f}' for v in valleys)}) = {detail['dark_level']:,.5f}")
        iw, ib = detail["white_reference"], detail["black_reference"]
        lines.append(
            f"White ROI (inclusive): X={detail['white_roi_bounds'][0]}..{detail['white_roi_bounds'][2]}, "
            f"Y={detail['white_roi_bounds'][1]}..{detail['white_roi_bounds'][3]}, "
            f"N={detail['white_pixel_count']}, mean={iw:,.5f}"
        )
        lines.append(
            f"Black ROI (inclusive): X={detail['black_roi_bounds'][0]}..{detail['black_roi_bounds'][2]}, "
            f"Y={detail['black_roi_bounds'][1]}..{detail['black_roi_bounds'][3]}, "
            f"N={detail['black_pixel_count']}, mean={ib:,.5f}"
        )
        lines.append(
            f"Reference uniformity: White CV={detail['white_cv_percent']:.3f}%, "
            f"Black CV={detail['black_cv_percent']:.3f}% (recommended <= 10%)"
        )
        for warning in detail.get("reference_quality_warnings", []):
            lines.append(f"Reference quality warning: {warning}")
        lines.append(f"CTF0 = ({iw:,.5f} - {ib:,.5f}) / ({iw:,.5f} + {ib:,.5f}) = {detail['reference_ctf']:.8f} = {detail['reference_ctf']*100:.5f}%")
        lines.append(f"CTF_raw = ({detail['bright_level']:,.5f} - {detail['dark_level']:,.5f}) / ({detail['bright_level']:,.5f} + {detail['dark_level']:,.5f}) = {detail['raw_ctf']:.8f} = {detail['raw_ctf']*100:.5f}%")
        lines.append(f"CTF_norm = CTF_raw / CTF0 = {detail['raw_ctf']:.8f} / {detail['reference_ctf']:.8f} = {detail['normalized_ctf']:.8f} = {detail['normalized_ctf']*100:.5f}%")
        lines.append("MTF(f) ~= pi/4 * [CTF(f) + CTF(3f)/3 - CTF(5f)/5 + CTF(7f)/7 - ...]")
        lines.append(f"First-order approximation = pi/4 * {detail['normalized_ctf']:.8f} = {detail['estimated_mtf']:.8f} = {detail['estimated_mtf']*100:.5f}%")
        lines.extend([f"Harmonic assumption: {detail['harmonic_assumption']}", ""])
    return "\n".join(lines)
