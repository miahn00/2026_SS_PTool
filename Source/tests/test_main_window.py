from __future__ import annotations

import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPoint, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox, QPushButton
from PySide6.QtGui import QPixmap
import pytest
import numpy as np
import tifffile

from imaging.roi import RoiData
from imaging.measurement_archive import save_measurement_archive
from camera import CameraConnectionSettings
from camera.camera_link_client import default_cam_file
from ui import MainWindow
from ui.main_window import _slanted_edge_live_label


def test_live_invalid_slanted_edge_label_shows_angle_contrast_and_reason() -> None:
    result = SimpleNamespace(
        status="INVALID",
        edge_angle_degrees=0.4,
        contrast_percent=8.2,
        message="각도 범위 및 대비 부족",
        quality_message="",
    )

    label = _slanted_edge_live_label(result, None)

    assert "각도 0.4°" in label
    assert "대비 8.2%" in label
    assert "각도 범위 및 대비 부족" in label


def test_main_window_starts_without_image(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    settings_path = tmp_path / "optical_settings.json"
    window = MainWindow(settings_path)

    assert window._frame is None
    assert not window.viewer.has_image
    assert window.windowTitle() == "SS Optical Performance Tool V1.1.0"
    assert not window.live_auto_result_checkbox.isChecked()
    assert window.analysis_panel.result_table.height() >= 128
    assert window.analysis_panel.profile_plot.isHidden()
    assert window.analysis_panel.fft_plot.isHidden()
    assert not window.analysis_panel.result_table.isHidden()
    assert window.measurement_mode_combo.currentText() == "Slanted Edge"
    assert window.roi_guide_off_radio.isChecked()
    assert not window.roi_guide_on_radio.isChecked()
    assert window.viewer._roi_guide_root is None
    assert window.viewer.minimumHeight() == 320
    assert window.analysis_dock.minimumHeight() == 260
    assert window.pixel_value_label.text() == "좌표: -  |  원본 밝기: -"
    assert window.slanted_edge_v002_checkbox.isChecked()
    assert not window.black_level_checkbox.isChecked()
    assert window.black_level_spin.value() == 25000
    assert not window.black_level_spin.isEnabled()
    assert not window.slanted_edge_v002_checkbox.isHidden()
    assert not hasattr(window, "roi_x_spin")
    assert not hasattr(window, "roi_width_spin")
    assert not hasattr(window, "roi_name_edit")
    assert not hasattr(window, "roi_direction_combo")
    assert not hasattr(window, "roi_active_check")
    assert not hasattr(window, "roi_judgment_check")
    assert all(
        button.text() != "선택 ROI 분석"
        for button in window.findChildren(QPushButton)
    )
    assert settings_path.exists()

    window.close()
    app.processEvents()


def test_repeated_file_open_clears_pending_roi_refresh_safely(
    tmp_path, monkeypatch
) -> None:
    app = QApplication.instance() or QApplication([])
    first = tmp_path / "first.tiff"
    second = tmp_path / "second.tiff"
    tifffile.imwrite(first, np.full((96, 128), 12000, dtype=np.uint16))
    tifffile.imwrite(second, np.full((80, 100), 34000, dtype=np.uint16))
    paths = iter([str(first), str(second)] * 10)
    monkeypatch.setattr(
        QFileDialog, "getOpenFileName",
        lambda *args, **kwargs: (next(paths), ""),
    )
    window = MainWindow(tmp_path / "optical_settings.json")
    window.measurement_mode_combo.setCurrentText("USAF 차트")
    window.usaf_normalized_checkbox.setChecked(True)

    for sequence in range(20):
        if window.viewer.has_image:
            window.viewer.add_roi(
                RoiData(
                    1, "ROI 1", 10, 10, 30, 8,
                    direction="V", geometry_type="LINE",
                )
            )
        window.open_image()
        app.processEvents()
        assert window.viewer.roi_data() == []
        assert window._frame is not None
        assert window._frame.width == (128 if sequence % 2 == 0 else 100)

    window.close()
    app.processEvents()


def test_file_open_is_blocked_while_distortion_worker_is_active(
    tmp_path, monkeypatch
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window._distortion_thread = object()  # active-state sentinel
    dialog_called = False

    def unexpected_dialog(*args, **kwargs):
        nonlocal dialog_called
        dialog_called = True
        return "", ""

    monkeypatch.setattr(QFileDialog, "getOpenFileName", unexpected_dialog)
    monkeypatch.setattr(QMessageBox, "information", lambda *args, **kwargs: None)

    window.open_image()

    assert not dialog_called
    window._distortion_thread = None
    window.close()
    app.processEvents()


def test_pixel_hover_shows_original_brightness_in_permanent_status(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window._frame = SimpleNamespace(
        image=np.array([[25000, 31415], [40000, 50000]], dtype=np.uint16)
    )

    window._show_pixel(1, 0, True)
    assert "X=1, Y=0" in window.pixel_value_label.text()
    assert "31415" in window.pixel_value_label.text()

    window._show_pixel(0, 0, False)
    assert window.pixel_value_label.text() == "좌표: -  |  원본 밝기: -"
    window.close()
    app.processEvents()


def test_usaf_roi_shows_imax_imin_preview_before_inspection(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    image = np.full((100, 120), 30000, dtype=np.uint16)
    for left in (20, 40, 60):
        image[20:70, left:left + 8] = 45000
    window._frame = SimpleNamespace(image=image)
    pixmap = QPixmap(120, 100)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 120, 100)
    window.measurement_mode_combo.setCurrentIndex(1)
    window.usaf_normalized_checkbox.setChecked(True)

    item = window.viewer.add_roi(RoiData(1, "ROI 1", 10, 20, 70, 50))
    app.processEvents()

    assert "Imax" in item._label.text()
    assert "Imin" in item._label.text()
    assert "45000.0" in item._label.text()
    assert "30000.0" in item._label.text()
    window.close()
    app.processEvents()


def test_normalized_reference_rois_show_applied_values_before_inspection(
    tmp_path,
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    image = np.full((80, 120), 30000, dtype=np.uint16)
    image[10:30, 10:30] = 58000
    image[40:60, 10:30] = 27000
    window._frame = SimpleNamespace(image=image, source_type="file")
    pixmap = QPixmap(120, 80)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 120, 80)
    window.measurement_mode_combo.setCurrentText("USAF 차트")
    window.usaf_normalized_checkbox.setChecked(True)

    white = window.viewer.add_roi(
        RoiData(
            1, "White Reference", 10, 10, 20, 20,
            include_in_judgment=False, roi_role="WHITE_REFERENCE",
        )
    )
    black = window.viewer.add_roi(
        RoiData(
            2, "Black Reference", 10, 40, 20, 20,
            include_in_judgment=False, roi_role="BLACK_REFERENCE",
        )
    )
    app.processEvents()

    assert "White 58000.0" in white._label.text()
    assert "Black 27000.0" in black._label.text()

    window._set_black_level_controls(True, 20000)
    app.processEvents()
    assert "White 38000.0" in white._label.text()
    assert "Black 7000.0" in black._label.text()
    window.close()
    app.processEvents()


def test_normalized_usaf_line_geometry_snaps_and_sets_bar_direction(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    pixmap = QPixmap(160, 120)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 160, 120)
    window.measurement_mode_combo.setCurrentIndex(1)
    window.usaf_normalized_checkbox.setChecked(True)

    horizontal = window.viewer._line_geometry((20, 40), (100, 47))
    vertical = window.viewer._line_geometry((80, 20), (74, 100))

    assert window.viewer._usaf_line_mode
    assert horizontal[2] == 81 and horizontal[3] >= 8
    assert horizontal[4] == "V"  # horizontal sample line crosses vertical bars
    assert vertical[2] >= 8 and vertical[3] == 81
    assert vertical[4] == "H"  # vertical sample line crosses horizontal bars
    window.close()
    app.processEvents()


def test_normalized_reference_role_uses_rectangle_on_next_drag(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    pixmap = QPixmap(160, 120)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 160, 120)
    window.measurement_mode_combo.setCurrentIndex(1)
    window.usaf_normalized_checkbox.setChecked(True)

    window.viewer.set_next_roi_role("WHITE_REFERENCE")

    assert window.viewer._next_roi_role == "WHITE_REFERENCE"
    assert window.viewer._usaf_line_mode
    # Reference dragging follows the normal rectangle path, not line snapping.
    assert window.viewer._drag_geometry((10, 10), (40, 35)) == (10, 10, 31, 26)
    window.close()
    app.processEvents()


def test_reference_button_does_not_convert_pattern_line(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    pixmap = QPixmap(160, 120)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 160, 120)
    window.measurement_mode_combo.setCurrentIndex(1)
    window.usaf_normalized_checkbox.setChecked(True)
    item = window.viewer.add_roi(
        RoiData(
            1, "ROI 1", 20, 40, 80, 8,
            direction="V", geometry_type="LINE",
        )
    )

    window._set_selected_roi_role("WHITE_REFERENCE")

    assert item.data.roi_role == "PATTERN"
    assert item.data.geometry_type == "LINE"
    assert window.viewer._next_roi_role == "WHITE_REFERENCE"
    assert window.viewer.selected_roi() is None
    window.close()
    app.processEvents()


def test_standard_usaf_roi_previews_levels_and_refreshes_black_level(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    image = np.full((100, 120), 30000, dtype=np.uint16)
    for left in (20, 40, 60):
        image[20:70, left:left + 8] = 45000
    window._frame = SimpleNamespace(image=image, source_type="file")
    pixmap = QPixmap(120, 100)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 120, 100)
    window.measurement_mode_combo.setCurrentIndex(1)
    assert not window.usaf_normalized_checkbox.isChecked()

    item = window.viewer.add_roi(RoiData(1, "ROI 1", 10, 20, 70, 50))
    app.processEvents()
    assert "Imax 45000.0" in item._label.text()
    assert "Imin 30000.0" in item._label.text()

    window._set_black_level_controls(True, 10000)
    app.processEvents()
    assert "Imax 35000.0" in item._label.text()
    assert "Imin 20000.0" in item._label.text()
    window.close()
    app.processEvents()


def test_live_usaf_preview_updates_from_new_camera_frame(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    first = np.full((100, 120), 30000, dtype=np.uint16)
    for left in (20, 40, 60):
        first[20:70, left:left + 8] = 45000
    window.measurement_mode_combo.setCurrentIndex(1)
    window._set_live_frame(first, 1, 30.0, "ACTIVE", True)
    item = window.viewer.add_roi(RoiData(1, "ROI 1", 10, 20, 70, 50))
    app.processEvents()
    assert "Imax 45000.0" in item._label.text()

    second = np.full((100, 120), 31000, dtype=np.uint16)
    for left in (20, 40, 60):
        second[20:70, left:left + 8] = 47000
    window._set_live_frame(second, 2, 30.0, "ACTIVE", False)
    QTest.qWait(250)
    app.processEvents()
    assert "Imax 47000.0" in item._label.text()
    assert "Imin 31000.0" in item._label.text()
    window.close()
    app.processEvents()


def test_measurement_data_restores_normalized_settings_and_exact_input(
    tmp_path, monkeypatch
) -> None:
    app = QApplication.instance() or QApplication([])
    original = np.full((80, 120), 30000, dtype=np.uint16)
    measured = np.full((80, 120), 31500, dtype=np.uint16)
    rendered = np.zeros((80, 120, 3), dtype=np.uint8)
    rois = [
        RoiData(1, "ROI 1", 10, 10, 40, 40, roi_role="PATTERN"),
        RoiData(2, "White Reference", 55, 10, 20, 20,
                include_in_judgment=False, roi_role="WHITE_REFERENCE"),
        RoiData(3, "Black Reference", 80, 10, 20, 20,
                include_in_judgment=False, roi_role="BLACK_REFERENCE"),
    ]
    archive = save_measurement_archive(
        tmp_path,
        mode="USAF 차트",
        image=original,
        measurement_input=measured,
        result_image=rendered,
        result={"overall_status": "PASS"},
        settings={
            "algorithm_version": "usaf-3bar-normalized-v1",
            "usaf_normalized_measurement": {
                "enabled": True,
                "center_band_width_pixels": 9,
            },
        },
        rois=rois,
    )
    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        lambda *args, **kwargs: (str(archive / "measurement.json"), ""),
    )
    window = MainWindow(tmp_path / "optical_settings.json")

    window.open_measurement_data()
    app.processEvents()

    assert np.array_equal(window._frame.image, measured)
    assert window.usaf_normalized_checkbox.isChecked()
    assert window.usaf_band_width_spin.value() == 9
    assert [roi.roi_role for roi in window.viewer.roi_data()] == [
        "PATTERN", "WHITE_REFERENCE", "BLACK_REFERENCE"
    ]
    window.close()
    app.processEvents()


def test_normalized_roi_delete_and_mode_changes_are_stable(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    image = np.full((100, 140), 30000, dtype=np.uint16)
    window._frame = SimpleNamespace(image=image)
    pixmap = QPixmap(140, 100)
    pixmap.fill(Qt.GlobalColor.black)
    window.viewer.set_image(pixmap, 140, 100)
    window.measurement_mode_combo.setCurrentIndex(1)
    window.usaf_normalized_checkbox.setChecked(True)

    for sequence in range(20):
        window.viewer.add_roi(
            RoiData(1, "ROI 1", 10 + sequence % 3, 10, 40, 40)
        )
        app.processEvents()
        assert window.viewer.delete_selected_roi()
        window.measurement_mode_combo.setCurrentIndex(sequence % 4)
        window.measurement_mode_combo.setCurrentIndex(1)
        app.processEvents()

    assert window.viewer.roi_data() == []
    window.close()
    app.processEvents()


def test_live_roi_inspection_uses_selected_interval(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window._camera_settings = CameraConnectionSettings(
        default_cam_file(), inspection_interval_ms=1000
    )

    window._start_live_roi_inspection()

    assert window._live_roi_inspection
    assert window._live_analysis_timer.interval() == 1000
    assert window.analyze_all_button.text() == "실시간 ROI 검사 종료 및 결과 확정"
    window._stop_live_roi_inspection()
    window.close()
    app.processEvents()


def test_live_slanted_edge_auto_finalizes_after_two_passes(
    tmp_path, monkeypatch
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.live_auto_result_checkbox.setChecked(True)
    window._live_roi_inspection = True
    measurement = SimpleNamespace(mtf_at_reference_frequency_percent=42.0)
    roi_result = SimpleNamespace(
        roi_number=1,
        result=SimpleNamespace(status="PASS", evaluation=measurement),
    )
    result = SimpleNamespace(overall_status="PASS", roi_results=(roi_result,))
    outcome = {
        "result": result,
        "image": np.ones((32, 32), dtype=np.uint16),
        "rois": [RoiData(1, "ROI 1", 0, 0, 32, 32)],
        "mode": "Slanted Edge",
        "frame_number": 77,
    }
    presented = []
    monkeypatch.setattr(window, "_set_live_frame", lambda *_args: None)
    monkeypatch.setattr(
        window,
        "_present_slanted_edge_result",
        lambda *args: presented.append(args),
    )

    window._show_live_roi_values(outcome)
    assert window._live_roi_inspection
    assert window._live_pass_streak == 1
    window._show_live_roi_values(outcome)

    assert not window._live_roi_inspection
    assert window._live_auto_finalized
    assert len(presented) == 1
    assert presented[0][3] == 77
    window.close()
    app.processEvents()


def test_ri_mode_hides_mtf_controls_and_disables_manual_rois(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")

    assert window.measurement_mode_combo.findText("RI") >= 0
    window.measurement_mode_combo.setCurrentText("RI")

    assert window.global_lp_spin.isHidden()
    assert window.global_mtf_spin.isHidden()
    assert window.global_frequency_tolerance_spin.isHidden()
    assert window.slanted_edge_v002_checkbox.isHidden()
    assert not window.ri_minimum_spin.isHidden()
    assert window.distortion_limit_spin.isHidden()
    assert window.roi_count_label.isHidden()
    assert window.clear_roi_button.isHidden()
    assert not window.viewer._roi_drawing_enabled

    window.measurement_mode_combo.setCurrentText("Slanted Edge")
    assert not window.global_lp_spin.isHidden()
    assert not window.slanted_edge_v002_checkbox.isHidden()
    assert window.ri_minimum_spin.isHidden()
    assert window.viewer._roi_drawing_enabled
    window.close()
    app.processEvents()


def test_distortion_mode_shows_default_limit_and_hides_roi_controls(
    tmp_path,
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")

    window.measurement_mode_combo.setCurrentText("Distortion")

    assert window.distortion_limit_spin.value() == pytest.approx(2.0)
    assert not window.distortion_limit_spin.isHidden()
    assert window.global_lp_spin.isHidden()
    assert window.ri_minimum_spin.isHidden()
    assert window.roi_count_label.isHidden()
    assert not window.viewer._roi_drawing_enabled
    window.close()
    app.processEvents()


def test_ri_mode_runs_dense_contour_measurement(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.set_image(QPixmap(100, 100), 100, 100)
    image = np.full((100, 100), 1000, dtype=np.uint16)
    image[:20, :20] = 800
    window._frame = type(
        "FrameStub",
        (),
        {
            "width": 100,
            "height": 100,
            "image": image,
            "source_path": tmp_path / "ri_test.tiff",
        },
    )()
    window.measurement_mode_combo.setCurrentText("RI")
    window.ri_minimum_spin.setValue(75.0)

    window._analyze_all_rois()

    assert window.analysis_panel.result_table.rowCount() == 9
    assert len(window.viewer._ri_grid_items) == 18
    assert window._ri_contour_dialog is not None
    assert not window._ri_contour_dialog.isHidden()
    assert window.analysis_panel.scroll_area.widgetResizable()
    figure_text = "\n".join(
        text.get_text() for text in window._ri_contour_dialog.figure.texts
    )
    assert "분석 일시:" in figure_text
    assert "파일명: ri_test.tiff" in figure_text
    assert "코너 RI" in figure_text
    assert "판정 방식:" in figure_text
    assert "결과: PASS" in figure_text
    assert "RI 판정: PASS" in window.analysis_panel.overall_label.text()
    window.close()
    app.processEvents()


def test_usaf_mode_uses_common_evaluation_frequency(
    tmp_path,
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.set_image(QPixmap(640, 480), 640, 480)
    window._frame = type(
        "FrameStub", (), {"width": 640, "height": 480}
    )()
    window.viewer.add_roi(RoiData(1, "ROI 1", 10, 10, 100, 80))

    window.measurement_mode_combo.setCurrentText("USAF 차트")
    window.global_lp_spin.setValue(6.35)

    roi = window.viewer.selected_roi().data
    assert roi.usaf_group is None
    assert roi.usaf_element is None
    assert roi.usaf_frequency_lpmm == pytest.approx(6.35)
    assert not hasattr(window, "roi_usaf_frequency_spin")
    assert not hasattr(window, "roi_usaf_custom_check")
    assert not hasattr(window, "roi_usaf_group_spin")
    assert not hasattr(window, "roi_usaf_element_spin")
    assert not window.global_frequency_tolerance_spin.isHidden()
    assert not window.analysis_dock.isHidden()

    window.measurement_mode_combo.setCurrentText("Slanted Edge")
    assert window.global_frequency_tolerance_spin.isHidden()
    assert not window.analysis_dock.isHidden()
    window.close()
    app.processEvents()


def test_usaf_measurement_opens_profile_popup(tmp_path, monkeypatch) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    x = np.arange(128)
    bars = np.where((x // 8) % 2 == 0, 50000, 10000).astype(np.uint16)
    image = np.tile(bars, (96, 1))
    window.viewer.set_image(QPixmap(128, 96), 128, 96)
    window.viewer.add_roi(RoiData(1, "ROI 1", 0, 0, 128, 96))
    window._frame = SimpleNamespace(
        image=image,
        width=128,
        height=96,
        source_path=tmp_path / "usaf16.tiff",
        source_type="file",
        frame_number=0,
    )
    window.measurement_mode_combo.setCurrentText("USAF 차트")
    saved = []
    monkeypatch.setattr(window, "_save_measurement", lambda **kwargs: saved.append(kwargs))

    window._analyze_all_rois()

    assert window._usaf_result_dialog is not None
    assert window._usaf_result_dialog.tabs.count() == 1
    assert not window.analysis_dock.isHidden()
    assert window.analysis_panel.profile_plot.isHidden()
    assert window.analysis_panel.fft_plot.isHidden()
    assert window.analysis_panel.result_table.rowCount() == 1
    assert "전체 판정:" in window.analysis_panel.overall_label.text()
    assert saved[0]["popup_figure"] is window._usaf_result_dialog.figure
    assert saved[0]["result"].roi_results[0].raw_profile.shape == (128,)
    window.close()
    app.processEvents()


def test_evaluation_frequency_updates_all_roi_frequencies(
    tmp_path,
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.set_image(QPixmap(640, 480), 640, 480)
    window._frame = type(
        "FrameStub", (), {"width": 640, "height": 480}
    )()
    window.viewer.add_roi(
        RoiData(1, "ROI 1", 10, 10, 100, 80, usaf_frequency_lpmm=5.657)
    )
    window.viewer.add_roi(
        RoiData(2, "ROI 2", 140, 10, 100, 80, usaf_frequency_lpmm=6.350)
    )
    window.measurement_mode_combo.setCurrentText("USAF 차트")

    window.global_lp_spin.setValue(6.0)

    rois = sorted(window.viewer.roi_data(), key=lambda roi: roi.number)
    assert rois[0].usaf_frequency_lpmm == pytest.approx(6.0)
    assert rois[1].usaf_frequency_lpmm == pytest.approx(6.0)

    window.close()
    app.processEvents()


def test_roi_options_are_normalized_to_fixed_defaults(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.set_image(QPixmap(640, 480), 640, 480)
    window.viewer.add_roi(
        RoiData(
            1,
            "Custom name",
            10,
            10,
            100,
            80,
            active=False,
            direction="H",
            include_in_judgment=False,
        )
    )

    roi = window.viewer.roi_data()[0]
    assert roi.name == "ROI 1"
    assert roi.direction == "Auto"
    assert roi.active
    assert roi.include_in_judgment
    window.close()
    app.processEvents()


def test_main_window_loads_existing_optical_settings(tmp_path) -> None:
    from models import OpticalSettings, save_optical_settings

    app = QApplication.instance() or QApplication([])
    settings_path = tmp_path / "optical_settings.json"
    save_optical_settings(
        settings_path,
        OpticalSettings(
            camera_model="AUTO LOAD",
            magnification=0.5,
            evaluation_frequency_lpmm=12.0,
            target_mtf_percent=40.0,
            pattern_frequency_tolerance_percent=25.0,
        ),
    )

    window = MainWindow(settings_path)

    assert window._optical_settings.camera_model == "AUTO LOAD"
    assert window._optical_settings.magnification == 0.5
    assert window.global_lp_spin.value() == 12.0
    assert window.global_mtf_spin.value() == 40.0
    assert window.global_frequency_tolerance_spin.value() == 25.0
    window.close()
    app.processEvents()


def test_common_evaluation_settings_are_saved_and_reloaded(tmp_path) -> None:
    from models import load_optical_settings

    app = QApplication.instance() or QApplication([])
    settings_path = tmp_path / "optical_settings.json"
    window = MainWindow(settings_path)

    window.global_lp_spin.setValue(10.0)
    window.global_mtf_spin.setValue(30.0)
    window.global_frequency_tolerance_spin.setValue(30.0)
    window.ri_minimum_spin.setValue(82.0)
    window.distortion_limit_spin.setValue(1.25)

    saved = load_optical_settings(settings_path)
    assert saved.evaluation_frequency_lpmm == 10.0
    assert saved.target_mtf_percent == 30.0
    assert saved.pattern_frequency_tolerance_percent == 30.0
    assert saved.ri_minimum_percent == 82.0
    assert saved.distortion_limit_percent == 1.25
    window.close()

    restarted = MainWindow(settings_path)
    assert restarted.global_lp_spin.value() == 10.0
    assert restarted.global_mtf_spin.value() == 30.0
    assert restarted.global_frequency_tolerance_spin.value() == 30.0
    assert restarted.ri_minimum_spin.value() == 82.0
    assert restarted.distortion_limit_spin.value() == 1.25
    restarted.close()
    app.processEvents()


def test_viewer_limits_rois_and_clamps_position() -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow()
    window.viewer.set_image(QPixmap(640, 480), 640, 480)

    for number in range(1, 6):
        window.viewer.add_roi(
            RoiData(number, f"ROI {number}", number * 10, number * 10, 100, 80)
        )

    with pytest.raises(ValueError, match="Pattern ROI"):
        window.viewer.add_roi(RoiData(6, "ROI 6", 0, 0, 20, 20))

    item = window.viewer.selected_roi()
    assert item is not None
    item.setPos(1000, 1000)
    data = item.to_data()
    assert data.x == 540
    assert data.y == 400

    window.close()
    app.processEvents()


def test_slanted_edge_drag_creates_at_least_32_pixels(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.resize(640, 480)
    window.viewer.set_image(QPixmap(640, 480), 640, 480)
    window.viewer.actual_size()
    window.show()
    app.processEvents()

    start = window.viewer.mapFromScene(100, 80)
    end = window.viewer.mapFromScene(105, 84)
    QTest.mousePress(
        window.viewer.viewport(), Qt.MouseButton.LeftButton, pos=start
    )
    QTest.mouseMove(window.viewer.viewport(), end, delay=10)
    QTest.mouseRelease(
        window.viewer.viewport(), Qt.MouseButton.LeftButton, pos=end
    )
    app.processEvents()

    roi = window.viewer.roi_data()[0]
    assert (roi.x, roi.y, roi.width, roi.height) == (100, 80, 32, 32)
    assert window.viewer.selected_roi().minimum_size == 32

    window.measurement_mode_combo.setCurrentText("USAF 차트")
    assert window.viewer.selected_roi().minimum_size == 8
    window.close()
    app.processEvents()


def test_roi_guide_uses_center_and_diagonal_field_without_blocking_roi(
    tmp_path,
) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.resize(640, 512)
    pixmap = QPixmap(640, 512)
    window.viewer.set_image(pixmap, 640, 512)
    window.viewer.actual_size()
    window.show()
    app.processEvents()

    window.roi_guide_on_radio.setChecked(True)
    app.processEvents()

    horizontal = window.viewer._roi_guide_horizontal.line()
    vertical = window.viewer._roi_guide_vertical.line()
    field_06_rect = window.viewer._roi_guide_field_06.rect()
    field_07_rect = window.viewer._roi_guide_field_07.rect()
    expected_radius_06 = 0.6 * 0.5 * np.hypot(640, 512)
    expected_radius_07 = 0.7 * 0.5 * np.hypot(640, 512)
    assert (horizontal.x1(), horizontal.y1(), horizontal.x2(), horizontal.y2()) == (
        0.0,
        256.0,
        640.0,
        256.0,
    )
    assert (vertical.x1(), vertical.y1(), vertical.x2(), vertical.y2()) == (
        320.0,
        0.0,
        320.0,
        512.0,
    )
    assert field_06_rect.center().x() == pytest.approx(320.0)
    assert field_06_rect.center().y() == pytest.approx(256.0)
    assert field_06_rect.width() / 2.0 == pytest.approx(expected_radius_06)
    assert field_07_rect.center().x() == pytest.approx(320.0)
    assert field_07_rect.center().y() == pytest.approx(256.0)
    assert field_07_rect.width() / 2.0 == pytest.approx(expected_radius_07)

    start = window.viewer.mapFromScene(320, 256)
    end = window.viewer.mapFromScene(360, 296)
    QTest.mousePress(
        window.viewer.viewport(), Qt.MouseButton.LeftButton, pos=start
    )
    QTest.mouseMove(window.viewer.viewport(), end, delay=10)
    QTest.mouseRelease(
        window.viewer.viewport(), Qt.MouseButton.LeftButton, pos=end
    )
    app.processEvents()
    assert len(window.viewer.roi_data()) == 1

    window.measurement_mode_combo.setCurrentText("RI")
    assert window.viewer._roi_guide_root is None
    assert window.roi_guide_widget.isHidden()
    window.measurement_mode_combo.setCurrentText("Slanted Edge")
    assert window.viewer._roi_guide_root is not None
    window.roi_guide_off_radio.setChecked(True)
    assert window.viewer._roi_guide_root is None
    window.close()
    app.processEvents()


def test_drag_creates_roi_and_delete_key_removes_it(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path / "optical_settings.json")
    window.viewer.resize(640, 480)
    window.viewer.set_image(QPixmap(640, 480), 640, 480)
    window.viewer.actual_size()
    window.show()
    app.processEvents()

    start = window.viewer.mapFromScene(100, 80)
    end = window.viewer.mapFromScene(220, 180)
    QTest.mousePress(
        window.viewer.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(start),
    )
    QTest.mouseMove(window.viewer.viewport(), QPoint(end), delay=10)
    QTest.mouseRelease(
        window.viewer.viewport(),
        Qt.MouseButton.LeftButton,
        pos=QPoint(end),
    )
    app.processEvents()

    assert len(window.viewer.roi_data()) == 1
    assert window.viewer.roi_data()[0].number == 1
    assert window.viewer.roi_data()[0].reference_frequency_lpmm == 15.0
    assert window.viewer.roi_data()[0].target_mtf_at_reference_percent == 30.0

    created = window.viewer.roi_data()[0]
    original_width = created.width
    original_height = created.height
    handle = window.viewer.mapFromScene(
        created.x + created.width,
        created.y + created.height,
    )
    resized = handle + QPoint(30, 20)
    QTest.mousePress(
        window.viewer.viewport(),
        Qt.MouseButton.LeftButton,
        pos=handle,
    )
    QTest.mouseMove(window.viewer.viewport(), resized, delay=10)
    QTest.mouseRelease(
        window.viewer.viewport(),
        Qt.MouseButton.LeftButton,
        pos=resized,
    )
    app.processEvents()
    assert window.viewer.roi_data()[0].width > original_width
    assert window.viewer.roi_data()[0].height > original_height

    enlarged = window.viewer.roi_data()[0]
    shrink_handle = window.viewer.mapFromScene(
        enlarged.x + enlarged.width,
        enlarged.y + enlarged.height,
    )
    shrink_target = window.viewer.mapFromScene(enlarged.x + 2, enlarged.y + 2)
    QTest.mousePress(
        window.viewer.viewport(),
        Qt.MouseButton.LeftButton,
        pos=shrink_handle,
    )
    QTest.mouseMove(window.viewer.viewport(), shrink_target, delay=10)
    QTest.mouseRelease(
        window.viewer.viewport(),
        Qt.MouseButton.LeftButton,
        pos=shrink_target,
    )
    app.processEvents()
    resized_roi = window.viewer.roi_data()[0]
    assert resized_roi.width == 32
    assert resized_roi.height == 32

    window.viewer.setFocus()
    QTest.keyClick(window.viewer, Qt.Key.Key_Delete)
    app.processEvents()
    assert window.viewer.roi_data() == []

    window.close()
    app.processEvents()
