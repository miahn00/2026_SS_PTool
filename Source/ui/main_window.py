"""영상 없이 시작할 수 있는 기본 메인 화면."""

from __future__ import annotations

from concurrent.futures import Future, ThreadPoolExecutor
from collections import deque
from datetime import datetime
from pathlib import Path
import time

import numpy as np
from app_version import APP_VERSION_TEXT
from PySide6.QtCore import QObject, QSignalBlocker, QThread, QTimer, Qt, Signal, Slot
from PySide6.QtGui import QAction, QColor, QImage, QPixmap
from PySide6.QtWidgets import (
    QButtonGroup,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QComboBox,
    QCheckBox,
    QDoubleSpinBox,
    QDockWidget,
    QSpinBox,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from imaging import (
    ImageFrame,
    ImageLoadError,
    load_image,
    to_display_uint8,
    window_to_uint8,
)
from imaging.measurement_archive import (
    load_measurement_manifest,
    render_result_overlay,
    save_measurement_archive,
)
from imaging.black_level import (
    DEFAULT_BLACK_LEVEL,
    RECOMMENDED_BLACK_LEVEL_MAX,
    RECOMMENDED_BLACK_LEVEL_MIN,
    apply_black_level,
    estimate_black_level,
    recommended_black_level,
    temporal_black_level,
)
from camera import CameraConnectionSettings, CameraLinkClient
from camera.camera_link_client import default_cam_file
from imaging.roi import MAXIMUM_ROI_COUNT, RoiData, load_rois, save_rois
from inspection import (
    MtfMeasurementSettings,
    analyze_roi,
    measure_bar_target_mtf,
    measure_rois_mtf,
    measure_rois_slanted_edge,
    measure_slanted_edge,
    measure_grid_relative_illumination,
    evaluate_minimum_ri,
    analyze_checkerboard,
    calculate_ctf,
    center_band_profiles,
    detect_three_bar_levels,
    extract_roi,
    measure_rois_usaf_normalized,
    normalized_calculation_text,
)
from models import OpticalSettings, load_optical_settings, save_optical_settings
from ui.analysis_panel import AnalysisPanel
from ui.camera_connection_dialog import CameraConnectionDialog
from ui.image_viewer import ImageViewer
from ui.optical_settings_dialog import OpticalSettingsDialog
from ui.ri_contour_dialog import RiContourDialog
from ui.distortion_result_dialog import DistortionResultDialog
from ui.slanted_edge_curve_dialog import SlantedEdgeCurveDialog
from ui.usaf_result_dialog import UsafResultDialog
from inspection.slanted_edge import SLANTED_EDGE_MINIMUM_ROI_SIZE


def _slanted_edge_live_label(result, value: float | None) -> str:
    """Return a compact live ROI label, including the reason for orange states."""
    if result.status not in {"INVALID", "OUT_OF_RANGE"}:
        return f"MTF {value:.1f}%" if value is not None else "MTF -"
    metrics = (
        f"각도 {result.edge_angle_degrees:.1f}° / "
        f"대비 {result.contrast_percent:.1f}%"
    )
    reason = result.message.strip() or result.quality_message.strip() or result.status
    return f"{metrics}\n{reason}"


class _DistortionWorker(QObject):
    finished = Signal(object)
    failed = Signal(str)

    def __init__(self, image: np.ndarray) -> None:
        super().__init__()
        self._image = image

    @Slot()
    def run(self) -> None:
        try:
            result = analyze_checkerboard(self._image)
        except Exception as exc:
            self.failed.emit(str(exc))
        else:
            self.finished.emit(result)


class _LiveAnalysisSignals(QObject):
    finished = Signal(object)
    failed = Signal(str)


class MainWindow(QMainWindow):
    """파일 입력 기반 광학 성능 측정 프로그램의 초기 화면."""

    def __init__(self, optical_settings_path: str | Path | None = None) -> None:
        super().__init__()
        self._frame: ImageFrame | None = None
        self._pixmap: QPixmap | None = None
        self._updating_window_controls = False
        self._optical_settings_path = (
            Path(optical_settings_path)
            if optical_settings_path is not None
            else Path.cwd() / "optical_settings.json"
        )
        self._optical_settings, settings_notice = self._load_or_create_settings()
        self._ri_contour_dialog: RiContourDialog | None = None
        self._distortion_result_dialog: DistortionResultDialog | None = None
        self._slanted_edge_curve_dialog: SlantedEdgeCurveDialog | None = None
        self._usaf_result_dialog: UsafResultDialog | None = None
        self._distortion_thread: QThread | None = None
        self._distortion_worker: _DistortionWorker | None = None
        self._distortion_analysis_image: np.ndarray | None = None
        self._distortion_analysis_frame_number = 0
        self._camera_client = CameraLinkClient(self)
        self._camera_client.connected.connect(self._camera_connected)
        self._camera_client.connectionFailed.connect(self._camera_error)
        self._camera_client.disconnected.connect(self._camera_disconnected)
        self._camera_client.frameReady.connect(self._camera_frame_received)
        self._camera_settings = CameraConnectionSettings(default_cam_file())
        self._latest_live_image: np.ndarray | None = None
        self._latest_live_frame_number = 0
        self._live_display_frozen = False
        self._live_roi_inspection = False
        self._live_analysis_future: Future | None = None
        self._live_pass_streak = 0
        self._live_auto_finalized = False
        self._live_value_history: dict[int, deque[float]] = {}
        self._live_value_ema: dict[int, float] = {}
        self._live_frame_buffer: deque[np.ndarray] = deque(maxlen=5)
        self._latest_live_measurement_image: np.ndarray | None = None
        self._black_level_samples: deque[tuple[float, int]] = deque()
        self._black_level_sampling_started: float | None = None
        self._black_level_estimated: int | None = None
        self._black_level_user_modified = False
        self._updating_black_level = False
        self._live_executor = ThreadPoolExecutor(max_workers=1)
        self._live_signals = _LiveAnalysisSignals(self)
        self._live_signals.finished.connect(self._show_live_roi_values)
        self._live_signals.failed.connect(self._show_live_roi_error)
        self._live_analysis_timer = QTimer(self)
        self._live_analysis_timer.timeout.connect(self._schedule_live_roi_analysis)
        self._roi_refresh_timer = QTimer(self)
        self._roi_refresh_timer.setSingleShot(True)
        self._roi_refresh_timer.timeout.connect(self._refresh_usaf_guides)
        self._measurement_archive_root = (
            self._optical_settings_path.parent / "measurement_results"
        )

        self.setWindowTitle(
            f"SS Optical Performance Tool {APP_VERSION_TEXT}"
        )
        self.resize(1280, 900)
        self._build_menu()
        self._build_content()
        self._build_analysis_dock()
        self._update_measurement_mode_ui()
        self.pixel_value_label = QLabel("좌표: -  |  원본 밝기: -")
        self.pixel_value_label.setMinimumWidth(260)
        self.statusBar().addPermanentWidget(self.pixel_value_label)
        self.statusBar().showMessage(settings_notice)

    def _load_or_create_settings(self) -> tuple[OpticalSettings, str]:
        if self._optical_settings_path.exists():
            try:
                settings = load_optical_settings(self._optical_settings_path)
                return settings, (
                    f"광학 설정 자동 불러오기 완료: "
                    f"{self._optical_settings_path.name}"
                )
            except ValueError as exc:
                return OpticalSettings(), (
                    f"광학 설정을 읽지 못해 기본값을 사용합니다: {exc}"
                )

        settings = OpticalSettings()
        try:
            save_optical_settings(self._optical_settings_path, settings)
            return settings, (
                f"초기 광학 설정 파일 생성 완료: "
                f"{self._optical_settings_path.name}"
            )
        except (OSError, ValueError) as exc:
            return settings, f"광학 설정 파일을 생성하지 못했습니다: {exc}"

    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("파일")
        open_action = QAction("열기...", self)
        open_action.setShortcut("Ctrl+O")
        open_action.triggered.connect(self.open_image)
        file_menu.addAction(open_action)

        load_measurement_action = QAction("측정 데이터 불러오기...", self)
        load_measurement_action.triggered.connect(self.open_measurement_data)
        file_menu.addAction(load_measurement_action)

        exit_action = QAction("종료", self)
        exit_action.triggered.connect(self.close)
        file_menu.addSeparator()
        file_menu.addAction(exit_action)

    def _build_content(self) -> None:
        open_button = QPushButton("영상 파일 열기")
        open_button.clicked.connect(self.open_image)
        self.live_connect_button = QPushButton("실시간 연결")
        self.live_connect_button.clicked.connect(self._toggle_live_connection)
        self.live_resume_button = QPushButton("실시간 화면 재개")
        self.live_resume_button.clicked.connect(self._resume_live_display)
        self.live_resume_button.setVisible(False)

        fit_button = QPushButton("화면 맞춤")
        fit_button.clicked.connect(self._fit_image)
        actual_button = QPushButton("100%")
        actual_button.clicked.connect(self._actual_size)
        auto_button = QPushButton("자동 Contrast")
        auto_button.clicked.connect(self._auto_contrast)
        optical_button = QPushButton("광학 설정")
        optical_button.clicked.connect(self._open_optical_settings)
        self.analyze_all_button = QPushButton("전체 ROI 검사")
        self.analyze_all_button.clicked.connect(self._analyze_all_rois)
        self.measurement_mode_combo = QComboBox()
        self.measurement_mode_combo.addItems(["Slanted Edge", "USAF 차트", "RI"])
        self.measurement_mode_combo.addItem("Distortion")
        self.measurement_mode_combo.currentIndexChanged.connect(
            self._measurement_mode_changed
        )
        self.live_auto_result_checkbox = QCheckBox(
            "전체 ROI PASS 시 자동 결과 표시"
        )
        self.live_auto_result_checkbox.setChecked(False)
        self.live_auto_result_checkbox.setToolTip(
            "Slanted Edge 실시간 검사에서 전체 ROI가 2회 연속 PASS하면 "
            "해당 프레임을 고정하고 결과를 자동 확정합니다."
        )

        toolbar = QHBoxLayout()
        toolbar.addWidget(open_button)
        toolbar.addWidget(self.live_connect_button)
        toolbar.addWidget(self.live_resume_button)
        toolbar.addWidget(fit_button)
        toolbar.addWidget(actual_button)
        toolbar.addWidget(auto_button)
        toolbar.addWidget(optical_button)
        toolbar.addWidget(self.analyze_all_button)
        toolbar.addWidget(QLabel("측정 모드"))
        toolbar.addWidget(self.measurement_mode_combo)
        toolbar.addWidget(self.live_auto_result_checkbox)
        toolbar.addStretch(1)

        self.viewer = ImageViewer()
        # Keep the complete application usable on displays around 1024 px
        # high; the image remains scalable inside the viewer.
        self.viewer.setMinimumSize(480, 320)
        self.viewer.pixelHovered.connect(self._show_pixel)
        self.viewer.zoomChanged.connect(self._show_zoom)
        self.viewer.roisChanged.connect(self._update_roi_count)

        self.info_view = QPlainTextEdit()
        self.info_view.setReadOnly(True)
        self.info_view.setPlaceholderText("영상 정보가 여기에 표시됩니다.")
        self.info_view.setMinimumWidth(280)

        self.minimum_spin = QSpinBox()
        self.maximum_spin = QSpinBox()
        for spin in (self.minimum_spin, self.maximum_spin):
            spin.setRange(0, 65535)
            spin.setEnabled(False)
        self.minimum_spin.valueChanged.connect(self._apply_display_window)
        self.maximum_spin.valueChanged.connect(self._apply_display_window)

        window_form = QFormLayout()
        window_form.addRow("표시 Min", self.minimum_spin)
        window_form.addRow("표시 Max", self.maximum_spin)
        window_frame = QFrame()
        window_frame.setLayout(window_form)

        self.clear_roi_button = QPushButton("전체 ROI 삭제")
        self.clear_roi_button.clicked.connect(self._clear_rois)
        self.save_roi_button = QPushButton("ROI 저장")
        self.save_roi_button.clicked.connect(self._save_rois)
        self.load_roi_button = QPushButton("ROI 불러오기")
        self.load_roi_button.clicked.connect(self._load_rois)

        roi_buttons = QHBoxLayout()
        roi_buttons.addWidget(self.clear_roi_button)
        roi_file_buttons = QHBoxLayout()
        roi_file_buttons.addWidget(self.save_roi_button)
        roi_file_buttons.addWidget(self.load_roi_button)

        self.roi_count_label = QLabel(f"ROI: 0 / {MAXIMUM_ROI_COUNT}")
        self.roi_help_label = QLabel(
            "빈 영상 영역 드래그: ROI 생성\nROI 선택 후 Delete: 개별 삭제"
        )
        self.global_lp_spin = QDoubleSpinBox()
        self.global_lp_spin.setRange(0.001, 100000)
        self.global_lp_spin.setDecimals(3)
        self.global_lp_spin.setValue(
            self._optical_settings.evaluation_frequency_lpmm
        )
        self.global_mtf_spin = QDoubleSpinBox()
        self.global_mtf_spin.setRange(0, 100)
        self.global_mtf_spin.setDecimals(2)
        self.global_mtf_spin.setValue(self._optical_settings.target_mtf_percent)
        self.slanted_edge_v002_checkbox = QCheckBox(
            "V0.0.2 LSF 보정 적용"
        )
        self.slanted_edge_v002_checkbox.setChecked(True)
        self.slanted_edge_v002_checkbox.setToolTip(
            "ON: V0.0.2 LSF 미분 보정 및 100% 초과값 유지\n"
            "OFF: V0.0.1 호환 계산(LSF 보정 없음, 100% 상한 적용)"
        )
        self.slanted_edge_v002_checkbox.toggled.connect(
            self._slanted_edge_method_changed
        )
        self.black_level_checkbox = QCheckBox("추정 Black Level 보정")
        self.black_level_checkbox.setChecked(False)
        self.black_level_checkbox.setToolTip(
            "uint16 원본 측정 배열에서 지정값을 차감합니다. "
            "원본 TIFF와 화면 표시에는 적용하지 않습니다."
        )
        self.black_level_checkbox.toggled.connect(self._black_level_toggled)
        self.black_level_spin = QSpinBox()
        self.black_level_spin.setRange(0, 65535)
        self.black_level_spin.setValue(DEFAULT_BLACK_LEVEL)
        self.black_level_spin.setEnabled(False)
        self.black_level_spin.valueChanged.connect(self._black_level_value_changed)
        self.black_level_status_label = QLabel(
            f"권장 {RECOMMENDED_BLACK_LEVEL_MIN}~{RECOMMENDED_BLACK_LEVEL_MAX}"
        )
        black_level_layout = QHBoxLayout()
        black_level_layout.setContentsMargins(0, 0, 0, 0)
        black_level_layout.addWidget(self.black_level_checkbox)
        black_level_layout.addWidget(self.black_level_spin)
        black_level_layout.addWidget(self.black_level_status_label)
        self.black_level_widget = QWidget()
        self.black_level_widget.setLayout(black_level_layout)
        self.usaf_normalized_checkbox = QCheckBox("3-Bar 정규화 검사")
        self.usaf_normalized_checkbox.setChecked(False)
        self.usaf_normalized_checkbox.setToolTip(
            "별도 White/Black 기준 ROI와 중심 측정 밴드의 3-Bar 봉우리·골을 사용합니다."
        )
        self.usaf_normalized_checkbox.toggled.connect(self._usaf_normalized_changed)
        self.usaf_band_width_spin = QSpinBox()
        self.usaf_band_width_spin.setRange(1, 31)
        self.usaf_band_width_spin.setSingleStep(2)
        self.usaf_band_width_spin.setValue(5)
        self.usaf_band_width_spin.setSuffix(" px")
        self.usaf_band_width_spin.valueChanged.connect(self._refresh_usaf_guides)
        self.usaf_pattern_button = QPushButton("선택 ROI → Pattern")
        self.usaf_white_button = QPushButton("선택 ROI → White 기준")
        self.usaf_black_button = QPushButton("선택 ROI → Black 기준")
        self.usaf_pattern_button.clicked.connect(lambda: self._set_selected_roi_role("PATTERN"))
        self.usaf_white_button.clicked.connect(lambda: self._set_selected_roi_role("WHITE_REFERENCE"))
        self.usaf_black_button.clicked.connect(lambda: self._set_selected_roi_role("BLACK_REFERENCE"))
        self.usaf_band_width_spin.setEnabled(False)
        self.usaf_pattern_button.setEnabled(False)
        self.usaf_white_button.setEnabled(False)
        self.usaf_black_button.setEnabled(False)
        usaf_role_layout = QVBoxLayout()
        usaf_role_layout.setContentsMargins(0, 0, 0, 0)
        usaf_role_layout.addWidget(self.usaf_normalized_checkbox)
        usaf_role_layout.addWidget(self.usaf_band_width_spin)
        usaf_role_layout.addWidget(self.usaf_pattern_button)
        usaf_role_layout.addWidget(self.usaf_white_button)
        usaf_role_layout.addWidget(self.usaf_black_button)
        self.usaf_normalized_widget = QWidget()
        self.usaf_normalized_widget.setLayout(usaf_role_layout)
        self.global_frequency_tolerance_spin = QDoubleSpinBox()
        self.global_frequency_tolerance_spin.setRange(0, 100)
        self.global_frequency_tolerance_spin.setDecimals(2)
        self.global_frequency_tolerance_spin.setValue(
            self._optical_settings.pattern_frequency_tolerance_percent
        )
        self.global_lp_spin.valueChanged.connect(self._apply_global_roi_settings)
        self.global_mtf_spin.valueChanged.connect(self._apply_global_roi_settings)
        self.global_frequency_tolerance_spin.valueChanged.connect(
            self._apply_global_roi_settings
        )
        self.ri_minimum_spin = QDoubleSpinBox()
        self.ri_minimum_spin.setRange(0, 100)
        self.ri_minimum_spin.setDecimals(2)
        self.ri_minimum_spin.setSuffix(" %")
        self.ri_minimum_spin.setSpecialValueText("미설정")
        self.ri_minimum_spin.setValue(self._optical_settings.ri_minimum_percent)
        self.ri_minimum_spin.valueChanged.connect(
            self._apply_global_roi_settings
        )
        self.distortion_limit_spin = QDoubleSpinBox()
        self.distortion_limit_spin.setRange(0, 100)
        self.distortion_limit_spin.setDecimals(2)
        self.distortion_limit_spin.setSuffix(" % 이하")
        self.distortion_limit_spin.setValue(
            self._optical_settings.distortion_limit_percent
        )
        self.distortion_limit_spin.valueChanged.connect(
            self._apply_global_roi_settings
        )
        self.roi_guide_off_radio = QRadioButton("OFF")
        self.roi_guide_on_radio = QRadioButton("ON")
        self.roi_guide_off_radio.setChecked(True)
        self.roi_guide_button_group = QButtonGroup(self)
        self.roi_guide_button_group.setExclusive(True)
        self.roi_guide_button_group.addButton(self.roi_guide_off_radio)
        self.roi_guide_button_group.addButton(self.roi_guide_on_radio)
        self.roi_guide_on_radio.toggled.connect(self._roi_guide_changed)
        guide_layout = QHBoxLayout()
        guide_layout.setContentsMargins(0, 0, 0, 0)
        guide_layout.addWidget(self.roi_guide_off_radio)
        guide_layout.addWidget(self.roi_guide_on_radio)
        guide_layout.addStretch(1)
        self.roi_guide_widget = QWidget()
        self.roi_guide_widget.setLayout(guide_layout)
        self.roi_guide_widget.setToolTip(
            "화면에만 중앙 십자선과 대각선 기준 0.7 Field 원을 표시합니다. "
            "측정 및 저장 영상에는 반영되지 않습니다."
        )
        global_form = QFormLayout()
        global_form.addRow("ROI 가이드", self.roi_guide_widget)
        global_form.addRow("평가 주파수 lp/mm", self.global_lp_spin)
        global_form.addRow("목표 MTF @ 평가주파수 %", self.global_mtf_spin)
        global_form.addRow("Slanted Edge 계산", self.slanted_edge_v002_checkbox)
        global_form.addRow("Black Level", self.black_level_widget)
        global_form.addRow("USAF 정규화", self.usaf_normalized_widget)
        global_form.addRow(
            "패턴 주파수 검증 허용오차 %",
            self.global_frequency_tolerance_spin,
        )
        global_form.addRow("최소 RI 판정 기준", self.ri_minimum_spin)
        global_form.addRow(
            "SMIA TV Distortion 판정 기준",
            self.distortion_limit_spin,
        )
        self.global_form = global_form
        global_frame = QFrame()
        global_frame.setFrameShape(QFrame.Shape.StyledPanel)
        global_frame.setLayout(global_form)

        right_layout = QVBoxLayout()
        right_layout.addWidget(window_frame)
        right_layout.addWidget(global_frame)
        right_layout.addWidget(self.roi_count_label)
        right_layout.addWidget(self.roi_help_label)
        right_layout.addLayout(roi_buttons)
        right_layout.addLayout(roi_file_buttons)
        right_layout.addWidget(self.info_view, stretch=1)
        right_widget = QWidget()
        right_widget.setLayout(right_layout)

        left_layout = QVBoxLayout()
        left_layout.addLayout(toolbar)
        left_layout.addWidget(self.viewer, stretch=1)
        left_widget = QWidget()
        left_widget.setLayout(left_layout)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(left_widget)
        splitter.addWidget(right_widget)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)

        root_layout = QHBoxLayout()
        root_layout.addWidget(splitter)
        root = QWidget()
        root.setLayout(root_layout)
        self.setCentralWidget(root)
        self._update_measurement_mode_ui()

    def _build_analysis_dock(self) -> None:
        self.analysis_panel = AnalysisPanel()
        self.analysis_dock = QDockWidget("ROI 분석", self)
        self.analysis_dock.setObjectName("roi_analysis_dock")
        self.analysis_dock.setWidget(self.analysis_panel)
        self.analysis_dock.setMinimumHeight(260)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.analysis_dock)

    def open_image(self) -> None:
        if self._camera_client.is_connected:
            QMessageBox.information(
                self,
                "영상 파일 열기",
                "실시간 연결을 해제한 후 영상 파일을 열어 주세요.",
            )
            return
        if self._distortion_thread is not None:
            QMessageBox.information(
                self,
                "영상 파일 열기",
                "Distortion 분석이 진행 중입니다. 분석 완료 후 다른 파일을 열어 주세요.",
            )
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "영상 파일 열기",
            "",
            "영상 파일 (*.tif *.tiff *.bmp *.jpg *.jpeg *.png);;TIFF (*.tif *.tiff);;BMP (*.bmp);;JPEG (*.jpg *.jpeg);;PNG (*.png)",
        )
        if not file_path:
            return

        try:
            frame = load_image(file_path)
            display = to_display_uint8(frame.image)
            pixmap = self._make_pixmap(display)
        except (ImageLoadError, ValueError) as exc:
            QMessageBox.critical(self, "영상 열기 오류", str(exc))
            self.statusBar().showMessage("영상 파일을 열지 못했습니다.")
            return

        viewer_blocker = self._prepare_for_file_replacement()
        self._frame = frame
        self._set_window_controls(frame)
        self._set_pixmap(pixmap)
        del viewer_blocker
        self._update_roi_count()
        self._update_info(frame)
        if self.black_level_checkbox.isChecked():
            self._set_file_black_level_recommendation(frame.image)
        self.statusBar().showMessage(f"열기 완료: {Path(file_path).name}")

    def open_measurement_data(self) -> None:
        """Restore an archived source image and its reproducibility settings."""
        if self._camera_client.is_connected:
            QMessageBox.information(
                self,
                "측정 데이터 불러오기",
                "실시간 연결을 해제한 후 측정 데이터를 불러와 주세요.",
            )
            return
        if self._distortion_thread is not None:
            QMessageBox.information(
                self,
                "측정 데이터 불러오기",
                "Distortion 분석이 진행 중입니다. 분석 완료 후 데이터를 불러와 주세요.",
            )
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "측정 데이터 불러오기",
            str(self._measurement_archive_root),
            "측정 데이터 (measurement.json);;JSON (*.json)",
        )
        if not file_path:
            return
        try:
            payload, image_path = load_measurement_manifest(
                file_path, prefer_measurement_input=True
            )
            frame = load_image(image_path)
            display = to_display_uint8(frame.image)
            mode = str(payload.get("measurement_mode", "Slanted Edge"))
            if self.measurement_mode_combo.findText(mode) < 0:
                raise ValueError(f"지원하지 않는 측정 모드입니다: {mode}")
            settings = payload.get("settings", {})
            if not isinstance(settings, dict):
                raise ValueError("저장된 측정 설정 형식이 올바르지 않습니다.")
            rois = [RoiData.from_dict(value) for value in payload.get("rois", [])]
            for roi in rois:
                roi.validate(frame.width, frame.height)
        except (ImageLoadError, OSError, TypeError, ValueError) as exc:
            QMessageBox.critical(self, "측정 데이터 불러오기 오류", str(exc))
            return

        viewer_blocker = self._prepare_for_file_replacement()
        self._frame = frame
        self._set_window_controls(frame)
        self._set_pixmap(self._make_pixmap(display))
        del viewer_blocker
        self._update_info(frame)
        self.measurement_mode_combo.setCurrentText(mode)
        for key in ("pixel_pitch_x_um", "pixel_pitch_y_um", "magnification"):
            if key in settings:
                setattr(self._optical_settings, key, float(settings[key]))
        if "evaluation_frequency_lpmm" in settings:
            self.global_lp_spin.setValue(float(settings["evaluation_frequency_lpmm"]))
        if "target_mtf_percent" in settings:
            self.global_mtf_spin.setValue(float(settings["target_mtf_percent"]))
        if "pattern_frequency_tolerance_percent" in settings:
            self.global_frequency_tolerance_spin.setValue(
                float(settings["pattern_frequency_tolerance_percent"])
            )
        if "ri_minimum_percent" in settings:
            self.ri_minimum_spin.setValue(float(settings["ri_minimum_percent"]))
        if "distortion_limit_percent" in settings:
            self.distortion_limit_spin.setValue(
                float(settings["distortion_limit_percent"])
            )
        if "lsf_derivative_correction" in settings:
            self.slanted_edge_v002_checkbox.setChecked(
                bool(settings["lsf_derivative_correction"])
            )
        black_settings = settings.get("black_level_correction", {})
        if isinstance(black_settings, dict):
            enabled = bool(black_settings.get("enabled", False))
            applied = int(black_settings.get("applied_level", DEFAULT_BLACK_LEVEL))
            self._set_black_level_controls(enabled, applied)
            estimated = black_settings.get("estimated_level")
            self._black_level_estimated = (
                int(estimated) if estimated is not None else None
            )
            self._update_black_level_status()
        else:
            self._set_black_level_controls(False, DEFAULT_BLACK_LEVEL)
        normalized_settings = settings.get("usaf_normalized_measurement", {})
        normalized_enabled = False
        if isinstance(normalized_settings, dict):
            normalized_enabled = bool(normalized_settings.get("enabled", False))
            band_width = normalized_settings.get("center_band_width_pixels")
            if band_width is not None:
                self.usaf_band_width_spin.setValue(int(band_width))
        if str(payload.get("algorithm_version", "")).startswith(
            "usaf-3bar-normalized"
        ):
            normalized_enabled = True
        self.usaf_normalized_checkbox.setChecked(normalized_enabled)
        if rois and mode not in {"RI", "Distortion"}:
            self.viewer.replace_rois(rois)
        self.statusBar().showMessage(
            f"측정 데이터 불러오기 완료: {payload.get('measurement_id', Path(file_path).parent.name)}"
        )

    def _measurement_settings(self, algorithm_version: str) -> dict:
        return {
            "algorithm_version": algorithm_version,
            "pixel_pitch_x_um": self._optical_settings.pixel_pitch_x_um,
            "pixel_pitch_y_um": self._optical_settings.pixel_pitch_y_um,
            "magnification": self._optical_settings.magnification,
            "evaluation_frequency_lpmm": self.global_lp_spin.value(),
            "target_mtf_percent": self.global_mtf_spin.value(),
            "pattern_frequency_tolerance_percent": (
                self.global_frequency_tolerance_spin.value()
            ),
            "ri_minimum_percent": self.ri_minimum_spin.value(),
            "distortion_limit_percent": self.distortion_limit_spin.value(),
            "lsf_derivative_correction": (
                self.slanted_edge_v002_checkbox.isChecked()
            ),
            "ri_grid_rows": 25,
            "ri_grid_columns": 33,
            "ri_inner_fraction": 0.5,
            "distortion_model": "5th order radial with decentering",
            "black_level_correction": self._black_level_settings(),
            "usaf_normalized_measurement": {
                "enabled": self.usaf_normalized_checkbox.isChecked(),
                "method": "CENTER_BAND_3BAR_NORMALIZED",
                "center_band_width_pixels": self.usaf_band_width_spin.value(),
                "reference_roi_method": "SEPARATE_WHITE_BLACK_ROIS",
                "coltman_method": "FIRST_ORDER_HARMONICS_ZERO",
            },
        }

    def _save_measurement(
        self,
        *,
        mode: str,
        image: np.ndarray,
        result_image: np.ndarray,
        result,
        algorithm_version: str,
        rois: list[RoiData] | None = None,
        frame_number: int | None = None,
        popup_figure=None,
        black_level: int | None = None,
        measurement_input: np.ndarray | None = None,
        calculation_text: str | None = None,
    ) -> Path | None:
        source_type = (
            "camera"
            if self._frame and getattr(self._frame, "source_type", "file") == "camera"
            else "file"
        )
        source_path = getattr(self._frame, "source_path", None)
        actual_frame_number = (
            int(frame_number)
            if frame_number is not None
            else int(getattr(self._frame, "frame_number", 0))
        )
        try:
            corrected_image = (
                apply_black_level(image, black_level)
                if black_level is not None else None
            )
            settings = self._measurement_settings(algorithm_version)
            black_settings = settings["black_level_correction"]
            black_settings["enabled"] = black_level is not None
            black_settings["applied_level"] = black_level
            archive = save_measurement_archive(
                self._measurement_archive_root,
                mode=mode,
                image=image,
                result_image=result_image,
                result=result,
                settings=settings,
                rois=rois,
                frame_number=actual_frame_number,
                source_type=source_type,
                source_filename=Path(source_path).name if source_path else "",
                popup_figure=popup_figure,
                corrected_image=corrected_image,
                measurement_input=measurement_input,
                calculation_text=calculation_text,
            )
        except (OSError, TypeError, ValueError) as exc:
            QMessageBox.warning(
                self,
                "측정 데이터 저장 오류",
                f"측정 결과는 표시하지만 데이터를 저장하지 못했습니다.\n{exc}",
            )
            return None
        self.statusBar().showMessage(f"측정 데이터 저장 완료: {archive}")
        return archive

    def _toggle_live_connection(self) -> None:
        if self._camera_client.is_connected:
            self._stop_live_roi_inspection()
            self._camera_client.disconnect_camera()
            return
        dialog = CameraConnectionDialog(self._camera_settings, self)
        if not dialog.exec():
            return
        self._camera_settings = dialog.settings()
        self.live_connect_button.setEnabled(False)
        self.statusBar().showMessage("Camera Link 연결 중...")
        try:
            self._camera_client.connect_camera(self._camera_settings)
        except (OSError, RuntimeError, ValueError) as exc:
            self.live_connect_button.setEnabled(True)
            QMessageBox.critical(self, "실시간 연결 오류", str(exc))

    @Slot(str)
    def _camera_connected(self, message: str) -> None:
        self.live_connect_button.setEnabled(True)
        self.live_connect_button.setText("실시간 연결 해제")
        self.statusBar().showMessage(f"Camera Link 연결 완료 | {message}".rstrip(" |"))

    @Slot(str)
    def _camera_error(self, message: str) -> None:
        self.live_connect_button.setEnabled(True)
        QMessageBox.critical(self, "Camera Link 오류", message)
        self.statusBar().showMessage(f"Camera Link 오류: {message}")

    @Slot()
    def _camera_disconnected(self) -> None:
        self._stop_live_roi_inspection()
        self.live_connect_button.setEnabled(True)
        self.live_connect_button.setText("실시간 연결")
        self.live_resume_button.setVisible(False)
        self._latest_live_image = None
        self._live_display_frozen = False

    @Slot(object, int, float, str)
    def _camera_frame_received(
        self, image: np.ndarray, frame_number: int, fps: float, channel_state: str
    ) -> None:
        first_camera_frame = self._frame is None or self._frame.source_type != "camera"
        if first_camera_frame and self.black_level_checkbox.isChecked():
            self._black_level_samples.clear()
            self._black_level_sampling_started = None
            self._black_level_estimated = None
            self._black_level_user_modified = False
        self._latest_live_image = image
        self._latest_live_frame_number = frame_number
        self._collect_live_black_level(image)
        if not self._live_display_frozen:
            self._set_live_frame(image, frame_number, fps, channel_state, first_camera_frame)
        if not self._live_display_frozen:
            self.statusBar().showMessage(
                f"Camera Link {channel_state} | {fps:.1f} FPS | Frame {frame_number}"
            )

    def _set_live_frame(
        self,
        image: np.ndarray,
        frame_number: int,
        fps: float,
        channel_state: str,
        reset_view: bool,
    ) -> None:
        self._frame = ImageFrame(
            image=np.array(image, copy=True),
            width=image.shape[1],
            height=image.shape[0],
            bit_depth=image.dtype.itemsize * 8,
            channels=1,
            source_type="camera",
            timestamp=datetime.now(),
            frame_number=frame_number,
            metadata={"fps": fps, "channel_state": channel_state},
        )
        if reset_view:
            self._set_window_controls(self._frame)
            display = to_display_uint8(self._frame.image)
        else:
            minimum = self.minimum_spin.value()
            maximum = self.maximum_spin.value()
            display = (
                window_to_uint8(self._frame.image, minimum, maximum)
                if maximum > minimum
                else to_display_uint8(self._frame.image)
            )
        self._set_pixmap(self._make_pixmap(display), reset_view=reset_view)
        if reset_view:
            self._update_info(self._frame)
        self._schedule_roi_refresh(200)

    def _resume_live_display(self) -> None:
        self._live_display_frozen = False
        self.live_resume_button.setVisible(False)
        if self._latest_live_image is not None:
            self._set_live_frame(
                self._latest_live_image,
                self._latest_live_frame_number,
                0.0,
                "ACTIVE",
                False,
            )
        self.statusBar().showMessage("실시간 화면을 재개했습니다.")

    @staticmethod
    def _make_pixmap(image: np.ndarray) -> QPixmap:
        contiguous = np.ascontiguousarray(image)
        if contiguous.ndim == 2:
            height, width = contiguous.shape
            qimage = QImage(
                contiguous.data,
                width,
                height,
                contiguous.strides[0],
                QImage.Format.Format_Grayscale8,
            )
        elif contiguous.ndim == 3 and contiguous.shape[2] == 3:
            height, width, _ = contiguous.shape
            qimage = QImage(
                contiguous.data,
                width,
                height,
                contiguous.strides[0],
                QImage.Format.Format_RGB888,
            )
        elif contiguous.ndim == 3 and contiguous.shape[2] == 4:
            height, width, _ = contiguous.shape
            qimage = QImage(
                contiguous.data,
                width,
                height,
                contiguous.strides[0],
                QImage.Format.Format_RGBA8888,
            )
        else:
            raise ValueError(f"표시할 수 없는 영상 형태입니다: {contiguous.shape}")

        return QPixmap.fromImage(qimage.copy())

    def _set_window_controls(self, frame: ImageFrame) -> None:
        maximum_allowed = 65535 if frame.bit_depth == 16 else 255
        self._updating_window_controls = True
        self.minimum_spin.setRange(0, maximum_allowed)
        self.maximum_spin.setRange(0, maximum_allowed)
        self.minimum_spin.setValue(int(frame.minimum))
        self.maximum_spin.setValue(int(frame.maximum))
        self.minimum_spin.setEnabled(True)
        self.maximum_spin.setEnabled(True)
        self._updating_window_controls = False

    def _prepare_for_file_replacement(self) -> QSignalBlocker:
        """Quiesce UI objects that may still reference the previous frame."""
        self._roi_refresh_timer.stop()
        self._live_analysis_timer.stop()
        self._live_pass_streak = 0
        self._live_auto_finalized = False
        self._live_value_history.clear()
        self._live_value_ema.clear()
        self._latest_live_measurement_image = None
        self.viewer.clear_usaf_center_guides()
        self.viewer.clear_ri_grid()
        for attribute in (
            "_usaf_result_dialog",
            "_slanted_edge_curve_dialog",
            "_ri_contour_dialog",
            "_distortion_result_dialog",
        ):
            dialog = getattr(self, attribute)
            if dialog is not None:
                dialog.close()
                setattr(self, attribute, None)
        if hasattr(self, "analysis_panel"):
            self.analysis_panel.clear_batch_result()

        # set_image() clears old graphics items.  Suppress their change signals
        # during the transition so a zero-delay guide refresh cannot run against
        # a half-replaced scene/frame.
        blocker = QSignalBlocker(self.viewer)
        self.viewer.clear_measurement_results()
        self.viewer.clear_rois()
        return blocker

    def _set_pixmap(self, pixmap: QPixmap, *, reset_view: bool = True) -> None:
        self._pixmap = pixmap
        if self._frame is None:
            return
        if reset_view:
            self.viewer.set_image(pixmap, self._frame.width, self._frame.height)
        else:
            self.viewer.update_pixmap(pixmap)

    def _apply_display_window(self) -> None:
        if self._updating_window_controls or self._frame is None:
            return
        minimum = self.minimum_spin.value()
        maximum = self.maximum_spin.value()
        if maximum <= minimum:
            return
        display = window_to_uint8(self._frame.image, minimum, maximum)
        self._set_pixmap(self._make_pixmap(display), reset_view=False)

    def _auto_contrast(self) -> None:
        if self._frame is None:
            return
        low, high = np.percentile(self._frame.image, (1.0, 99.0))
        if high <= low:
            low, high = self._frame.minimum, self._frame.maximum
        if high <= low:
            return
        self._updating_window_controls = True
        self.minimum_spin.setValue(int(low))
        self.maximum_spin.setValue(int(high))
        self._updating_window_controls = False
        self._apply_display_window()

    def _set_black_level_controls(self, enabled: bool, level: int) -> None:
        self._updating_black_level = True
        self.black_level_checkbox.setChecked(enabled)
        self.black_level_spin.setValue(max(0, min(65535, int(level))))
        self.black_level_spin.setEnabled(enabled)
        self._updating_black_level = False

    def _black_level_toggled(self, checked: bool) -> None:
        self.black_level_spin.setEnabled(checked)
        self._black_level_samples.clear()
        self._black_level_sampling_started = None
        self._black_level_estimated = None
        self._black_level_user_modified = False
        self._schedule_roi_refresh()
        if not checked:
            self._update_black_level_status()
            self._schedule_roi_refresh()
            return
        if self._frame is not None and self._frame.source_type != "camera":
            self._set_file_black_level_recommendation(self._frame.image)
        else:
            self.black_level_status_label.setText("Raw uint16 추정 대기")

    def _black_level_value_changed(self, _value: int) -> None:
        if not self._updating_black_level:
            self._black_level_user_modified = True
        self._update_black_level_status()
        self._schedule_roi_refresh()

    def _set_file_black_level_recommendation(self, image: np.ndarray) -> None:
        if image.dtype != np.uint16:
            self._set_black_level_controls(False, self.black_level_spin.value())
            self.black_level_status_label.setText("uint16 원본만 지원")
            return
        self._black_level_estimated = estimate_black_level(image)
        self._updating_black_level = True
        self.black_level_spin.setValue(
            recommended_black_level(self._black_level_estimated)
        )
        self._updating_black_level = False
        self._black_level_user_modified = False
        self._update_black_level_status()

    def _collect_live_black_level(self, image: np.ndarray) -> None:
        if not self.black_level_checkbox.isChecked() or image.dtype != np.uint16:
            return
        now = time.monotonic()
        if self._black_level_sampling_started is None:
            self._black_level_sampling_started = now
        self._black_level_samples.append((now, estimate_black_level(image)))
        while self._black_level_samples and now - self._black_level_samples[0][0] > 3.0:
            self._black_level_samples.popleft()
        elapsed = now - self._black_level_sampling_started
        values = [value for _, value in self._black_level_samples]
        if elapsed < 3.0 or len(values) < 2:
            self.black_level_status_label.setText(
                f"Raw 추정 중 {min(3.0, elapsed):.1f}/3.0초"
            )
            return
        self._black_level_estimated = temporal_black_level(values)
        if not self._black_level_user_modified:
            self._updating_black_level = True
            self.black_level_spin.setValue(
                recommended_black_level(self._black_level_estimated)
            )
            self._updating_black_level = False
        self._update_black_level_status()

    def _update_black_level_status(self) -> None:
        if not self.black_level_checkbox.isChecked():
            self.black_level_status_label.setText(
                f"OFF | 권장 {RECOMMENDED_BLACK_LEVEL_MIN}~{RECOMMENDED_BLACK_LEVEL_MAX}"
            )
            return
        estimated = (
            str(self._black_level_estimated)
            if self._black_level_estimated is not None else "-"
        )
        applied = self.black_level_spin.value()
        warning = (
            " | 권장범위 밖"
            if not RECOMMENDED_BLACK_LEVEL_MIN <= applied <= RECOMMENDED_BLACK_LEVEL_MAX
            else ""
        )
        self.black_level_status_label.setText(
            f"추정 {estimated} | 적용 {applied}{warning}"
        )

    def _active_black_level(self, image: np.ndarray) -> int | None:
        if not self.black_level_checkbox.isChecked():
            return None
        if image.dtype != np.uint16:
            return None
        return self.black_level_spin.value()

    def _measurement_image(
        self, image: np.ndarray, black_level: int | None = None
    ) -> np.ndarray:
        level = self._active_black_level(image) if black_level is None else black_level
        return apply_black_level(image, level) if level is not None else image

    def _black_level_settings(self) -> dict:
        enabled = self.black_level_checkbox.isChecked()
        return {
            "enabled": enabled,
            "method": "image_estimated_user_adjustable" if enabled else "OFF",
            "estimated_level": self._black_level_estimated if enabled else None,
            "recommended_min": RECOMMENDED_BLACK_LEVEL_MIN,
            "recommended_max": RECOMMENDED_BLACK_LEVEL_MAX,
            "applied_level": self.black_level_spin.value() if enabled else None,
            "user_modified": self._black_level_user_modified if enabled else False,
            "live_estimation_seconds": 3.0 if enabled else None,
        }

    def _fit_image(self) -> None:
        self.viewer.fit_to_window()

    def _actual_size(self) -> None:
        self.viewer.actual_size()

    def _show_zoom(self, zoom: float) -> None:
        self.statusBar().showMessage(f"Zoom: {zoom:.0f}%")

    def _show_pixel(self, x: int, y: int, valid: bool) -> None:
        if not valid or self._frame is None:
            self.pixel_value_label.setText("좌표: -  |  원본 밝기: -")
            return
        value = self._frame.image[y, x]
        if np.isscalar(value):
            value_text = str(value.item())
        else:
            value_text = ", ".join(str(item) for item in value.tolist())
        self.pixel_value_label.setText(
            f"좌표: X={x}, Y={y}  |  원본 밝기: {value_text}"
        )

    def _clear_rois(self) -> None:
        self.viewer.clear_rois()

    def _save_rois(self) -> None:
        if self._frame is None:
            QMessageBox.information(self, "ROI", "먼저 영상 파일을 열어 주세요.")
            return
        file_path, _ = QFileDialog.getSaveFileName(
            self,
            "ROI 저장",
            "roi_settings.json",
            "JSON (*.json)",
        )
        if not file_path:
            return
        try:
            save_rois(file_path, self.viewer.roi_data())
        except OSError as exc:
            QMessageBox.critical(self, "ROI 저장 오류", str(exc))
            return
        self.statusBar().showMessage(f"ROI 저장 완료: {Path(file_path).name}")

    def _load_rois(self) -> None:
        if self._frame is None:
            QMessageBox.information(self, "ROI", "먼저 영상 파일을 열어 주세요.")
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "ROI 불러오기",
            "",
            "JSON (*.json)",
        )
        if not file_path:
            return
        try:
            rois = load_rois(
                file_path, self._frame.width, self._frame.height,
                maximum_count=MAXIMUM_ROI_COUNT,
            )
            for roi in rois:
                self._normalize_roi_defaults(roi)
            if rois:
                self.global_lp_spin.setValue(rois[0].reference_frequency_lpmm)
                self.global_mtf_spin.setValue(
                    rois[0].target_mtf_at_reference_percent
                )
            self.viewer.replace_rois(rois)
        except ValueError as exc:
            QMessageBox.critical(self, "ROI 불러오기 오류", str(exc))
            return
        self.statusBar().showMessage(f"ROI 불러오기 완료: {Path(file_path).name}")

    @staticmethod
    def _normalize_roi_defaults(roi: RoiData) -> None:
        if roi.roi_role == "WHITE_REFERENCE":
            roi.name = "White Reference"
            roi.include_in_judgment = False
        elif roi.roi_role == "BLACK_REFERENCE":
            roi.name = "Black Reference"
            roi.include_in_judgment = False
        else:
            roi.name = f"ROI {roi.number}"
            roi.include_in_judgment = True
        is_line_pattern = (
            roi.roi_role == "PATTERN"
            and roi.geometry_type == "LINE"
            and roi.direction in {"H", "V"}
        )
        if not is_line_pattern:
            roi.direction = "Auto"
        roi.active = True

    def _set_selected_roi_role(self, role: str) -> None:
        item = self.viewer.selected_roi()
        if (
            item is not None
            and self.usaf_normalized_checkbox.isChecked()
            and role in {"WHITE_REFERENCE", "BLACK_REFERENCE"}
            and item.data.geometry_type == "LINE"
        ):
            # A pattern line must not silently become a very narrow reference
            # region.  Keep it and arm the requested rectangular reference tool.
            item.setSelected(False)
            self.viewer.set_next_roi_role(role)
            role_name = "White Reference" if role == "WHITE_REFERENCE" else "Black Reference"
            self.statusBar().showMessage(
                f"{role_name} 사각 ROI를 새로 드래그하세요."
            )
            return
        if item is None:
            self.viewer.set_next_roi_role(role)
            role_name = {
                "PATTERN": "Pattern Line",
                "WHITE_REFERENCE": "White Reference 사각 ROI",
                "BLACK_REFERENCE": "Black Reference 사각 ROI",
            }[role]
            self.statusBar().showMessage(
                f"다음 측정 영역: {role_name}을(를) 드래그하세요."
            )
            return
        rois = self.viewer.roi_data()
        if role != "PATTERN" and any(
            roi.roi_role == role and roi.number != item.data.number for roi in rois
        ):
            QMessageBox.warning(self, "USAF 기준 ROI", "해당 기준 ROI는 하나만 지정할 수 있습니다.")
            return
        if role == "PATTERN" and sum(
            roi.roi_role == "PATTERN" and roi.number != item.data.number for roi in rois
        ) >= 5:
            QMessageBox.warning(self, "USAF Pattern ROI", "Pattern ROI는 최대 5개입니다.")
            return
        item.data.roi_role = role
        if role != "PATTERN":
            item.data.geometry_type = "RECT"
        self._normalize_roi_defaults(item.data)
        item.apply_data()
        self._update_roi_count()

    def _usaf_normalized_changed(self, checked: bool) -> None:
        self.usaf_band_width_spin.setEnabled(checked)
        for button in (self.usaf_pattern_button, self.usaf_white_button, self.usaf_black_button):
            button.setEnabled(checked)
        self.viewer.clear_measurement_results()
        self.viewer.set_usaf_line_mode(
            checked and self._is_usaf_mode(), self.usaf_band_width_spin.value()
        )
        if checked:
            self.roi_help_label.setText(
                "Pattern: 가로/세로 선 드래그 (최소 12 px) | White/Black: 기존 사각 ROI 선택 후 역할 지정"
            )
        self._refresh_usaf_guides()

    def _refresh_usaf_guides(self, *_args) -> None:
        self.viewer.set_usaf_line_mode(
            self._is_usaf_mode() and self.usaf_normalized_checkbox.isChecked(),
            self.usaf_band_width_spin.value(),
        )
        if self._is_usaf_mode():
            directions = self._update_usaf_roi_preview()
            if self.usaf_normalized_checkbox.isChecked():
                self.viewer.show_usaf_center_guides(
                    self.viewer.roi_data(), self.usaf_band_width_spin.value(), directions
                )
            else:
                self.viewer.clear_usaf_center_guides()
        else:
            self.viewer.clear_usaf_center_guides()

    def _schedule_roi_refresh(self, delay_ms: int = 0) -> None:
        """Coalesce previews without starving updates during live frames."""
        delay_ms = max(0, int(delay_ms))
        if not self._roi_refresh_timer.isActive():
            self._roi_refresh_timer.start(delay_ms)
        elif delay_ms == 0 and self._roi_refresh_timer.remainingTime() > 0:
            self._roi_refresh_timer.start(0)

    def _update_usaf_roi_preview(self) -> dict[int, str]:
        """Show center-band Imax/Imin immediately, before full inspection."""
        directions: dict[int, str] = {}
        if self._frame is None:
            return directions
        source = self._frame.image
        if (
            getattr(self._frame, "source_type", "file") == "camera"
            and self._latest_live_measurement_image is not None
        ):
            source = self._latest_live_measurement_image
        image = self._measurement_image(source)
        normalized = self.usaf_normalized_checkbox.isChecked()
        for roi in self.viewer.roi_data():
            try:
                if roi.roi_role in {"WHITE_REFERENCE", "BLACK_REFERENCE"}:
                    reference = extract_roi(image, roi).astype(np.float64)
                    if reference.ndim == 3:
                        reference = reference[..., :3].mean(axis=2)
                    value = float(reference.mean())
                    label = "White" if roi.roi_role == "WHITE_REFERENCE" else "Black"
                    self.viewer.set_roi_measurement_result(
                        roi.number, "PREVIEW", f"{label} {value:.1f}"
                    )
                    continue
                analysis = analyze_roi(image, roi)
                if analysis.status != "READY":
                    raise ValueError(analysis.message)
                direction = (
                    roi.direction
                    if roi.direction in {"H", "V"}
                    else analysis.detected_direction
                )
                directions[roi.number] = direction
                if normalized:
                    profile, peak_profile, valley_profile, _ = center_band_profiles(
                        extract_roi(image, roi),
                        direction,
                        self.usaf_band_width_spin.value(),
                    )
                    detail = detect_three_bar_levels(
                        profile, peak_profile, valley_profile
                    )
                    text = (
                        f"Imax {detail['bright_level']:.1f}\n"
                        f"Imin {detail['dark_level']:.1f}"
                    )
                else:
                    bright, dark, _, _ = calculate_ctf(analysis.raw_profile)
                    text = f"Imax {bright:.1f}\nImin {dark:.1f}"
                self.viewer.set_roi_measurement_result(
                    roi.number, "PREVIEW", text,
                )
            except ValueError:
                self.viewer.set_roi_measurement_result(
                    roi.number, "PREVIEW", "Imax/Imin 검출 대기"
                )
        return directions

    def _update_roi_count(self) -> None:
        rois = self.viewer.roi_data()
        for roi in rois:
            self._normalize_roi_defaults(roi)
            roi.reference_frequency_lpmm = self.global_lp_spin.value()
            roi.target_mtf_at_reference_percent = self.global_mtf_spin.value()
            roi.usaf_frequency_lpmm = self.global_lp_spin.value()
            roi.usaf_group = None
            roi.usaf_element = None
        self.roi_count_label.setText(
            f"ROI: Pattern {sum(r.roi_role == 'PATTERN' for r in rois)}/5 | "
            f"White {sum(r.roi_role == 'WHITE_REFERENCE' for r in rois)}/1 | "
            f"Black {sum(r.roi_role == 'BLACK_REFERENCE' for r in rois)}/1"
        )
        self.viewer.clear_measurement_results()
        # ROI deletion/resizing is delivered from a QGraphicsScene event.
        # Rebuild guide items after that event returns to avoid deleting and
        # recreating native graphics objects re-entrantly.
        self._schedule_roi_refresh()
        if hasattr(self, "analysis_panel"):
            self.analysis_panel.clear_batch_result()

    def _apply_global_roi_settings(self, *_args) -> None:
        self.viewer.clear_measurement_results()
        if hasattr(self, "analysis_panel"):
            self.analysis_panel.clear_batch_result()
        for roi in self.viewer.roi_data():
            self._normalize_roi_defaults(roi)
            roi.reference_frequency_lpmm = self.global_lp_spin.value()
            roi.target_mtf_at_reference_percent = self.global_mtf_spin.value()
            roi.usaf_frequency_lpmm = self.global_lp_spin.value()
            roi.usaf_group = None
            roi.usaf_element = None
        self._optical_settings.evaluation_frequency_lpmm = (
            self.global_lp_spin.value()
        )
        self._optical_settings.target_mtf_percent = self.global_mtf_spin.value()
        self._optical_settings.pattern_frequency_tolerance_percent = (
            self.global_frequency_tolerance_spin.value()
        )
        self._optical_settings.ri_minimum_percent = self.ri_minimum_spin.value()
        self._optical_settings.distortion_limit_percent = (
            self.distortion_limit_spin.value()
        )
        try:
            save_optical_settings(
                self._optical_settings_path,
                self._optical_settings,
            )
        except (OSError, ValueError) as exc:
            self.statusBar().showMessage(f"공통 평가 설정 자동 저장 실패: {exc}")
        else:
            self.statusBar().showMessage(
                f"공통 평가 설정 자동 저장 완료: "
                f"{self._optical_settings_path.name}"
            )

    def _open_optical_settings(self) -> None:
        dialog = OpticalSettingsDialog(self._optical_settings, self)
        if dialog.exec():
            settings = dialog.settings()
            try:
                save_optical_settings(self._optical_settings_path, settings)
            except (OSError, ValueError) as exc:
                QMessageBox.critical(
                    self,
                    "설정 저장 오류",
                    f"광학 설정을 저장하지 못했습니다.\n{exc}",
                )
                return
            self._optical_settings = settings
            self.statusBar().showMessage(
                f"광학 설정 적용 및 자동 저장 완료: "
                f"{self._optical_settings_path.name}"
            )

    def _analyze_selected_roi(self) -> None:
        if self._frame is None:
            QMessageBox.information(self, "ROI 분석", "먼저 영상 파일을 열어 주세요.")
            return
        item = self.viewer.selected_roi()
        if item is None:
            QMessageBox.information(self, "ROI 분석", "분석할 ROI를 선택해 주세요.")
            return
        if self._is_slanted_edge_mode():
            self._analyze_selected_slanted_edge(item)
            return
        black_level = self._active_black_level(self._frame.image)
        measurement_image = self._measurement_image(
            self._frame.image, black_level
        )
        try:
            result = analyze_roi(measurement_image, item.to_data())
        except ValueError as exc:
            QMessageBox.critical(self, "ROI 분석 오류", str(exc))
            return
        self.analysis_panel.show_result(result)
        if result.status != "READY":
            self.analysis_panel.show_mtf_error(result.message)
            self.statusBar().showMessage(
                f"{item.data.name} 분석: {result.status} - {result.message}"
            )
            return

        measurement_direction = (
            item.data.direction
            if item.data.direction in {"H", "V"}
            else result.detected_direction
        )
        pixel_pitch = (
            self._optical_settings.pixel_pitch_x_um
            if measurement_direction == "V"
            else self._optical_settings.pixel_pitch_y_um
        )
        settings = MtfMeasurementSettings(
            reference_frequency_lpmm=self.global_lp_spin.value(),
            target_mtf_percent=self.global_mtf_spin.value(),
            pixel_pitch_um=pixel_pitch,
            magnification=self._optical_settings.magnification,
            pattern_frequency_tolerance_percent=(
                self.global_frequency_tolerance_spin.value()
            ),
        )
        try:
            mtf_result = measure_bar_target_mtf(
                result.profile,
                settings,
                contrast_profile=result.raw_profile,
            )
        except ValueError as exc:
            self.analysis_panel.show_mtf_error(str(exc))
            self.statusBar().showMessage(f"{item.data.name} 분석: INVALID - {exc}")
            return
        self.analysis_panel.show_mtf_result(mtf_result)
        self.viewer.set_roi_measurement_result(
            item.data.number,
            mtf_result.status,
            (
                f"MTF@{mtf_result.reference_frequency_lpmm:.1f}: "
                f"{mtf_result.mtf_at_reference_frequency_percent:.1f}%"
                if mtf_result.mtf_at_reference_frequency_percent is not None
                else f"MTF@{mtf_result.reference_frequency_lpmm:.1f}: OOR"
            ),
        )
        self.statusBar().showMessage(
            f"{item.data.name}: {mtf_result.status} | "
            f"검출 {mtf_result.detected_frequency_lpmm:.3f} lp/mm | "
            f"MTF@기준 "
            f"{mtf_result.mtf_at_reference_frequency_percent if mtf_result.mtf_at_reference_frequency_percent is not None else 'OUT OF RANGE'}"
        )

    def _analyze_all_rois(self) -> None:
        if self._frame is None:
            QMessageBox.information(self, "전체 ROI 검사", "먼저 영상 파일을 열어 주세요.")
            return
        if self._is_distortion_mode():
            self._freeze_latest_live_frame()
            self._analyze_distortion()
            return
        if self._is_ri_mode():
            self._freeze_latest_live_frame()
            self._analyze_ri()
            return
        rois = self.viewer.roi_data()
        if not rois:
            QMessageBox.information(self, "전체 ROI 검사", "검사할 ROI가 없습니다.")
            return
        if self._camera_client.is_connected:
            if not self._live_roi_inspection:
                self._start_live_roi_inspection()
                return
            if self._latest_live_measurement_image is not None and self._frame is not None:
                self._frame.image = np.array(self._latest_live_measurement_image, copy=True)
                self._latest_live_image = np.array(self._latest_live_measurement_image, copy=True)
            self._stop_live_roi_inspection()
            self._freeze_latest_live_frame()
        if self._is_slanted_edge_mode():
            self._analyze_all_slanted_edge(rois)
            return

        image = np.array(self._frame.image, copy=True)
        black_level = self._active_black_level(image)
        measurement_image = self._measurement_image(image, black_level)
        normalized = self.usaf_normalized_checkbox.isChecked()
        try:
            if normalized:
                result = measure_rois_usaf_normalized(
                    measurement_image, rois,
                    reference_frequency_lpmm=self.global_lp_spin.value(),
                    target_mtf_percent=self.global_mtf_spin.value(),
                    pixel_pitch_x_um=self._optical_settings.pixel_pitch_x_um,
                    pixel_pitch_y_um=self._optical_settings.pixel_pitch_y_um,
                    magnification=self._optical_settings.magnification,
                    pattern_frequency_tolerance_percent=self.global_frequency_tolerance_spin.value(),
                    band_width=self.usaf_band_width_spin.value(),
                )
            else:
                result = measure_rois_mtf(
                    measurement_image, [roi for roi in rois if roi.roi_role == "PATTERN"],
                    reference_frequency_lpmm=self.global_lp_spin.value(),
                    target_mtf_percent=self.global_mtf_spin.value(),
                    pixel_pitch_x_um=self._optical_settings.pixel_pitch_x_um,
                    pixel_pitch_y_um=self._optical_settings.pixel_pitch_y_um,
                    magnification=self._optical_settings.magnification,
                    pattern_frequency_tolerance_percent=self.global_frequency_tolerance_spin.value(),
                )
        except ValueError as exc:
            QMessageBox.warning(self, "USAF 정규화 검사", str(exc))
            return
        if self._usaf_result_dialog is not None:
            self._usaf_result_dialog.close()
        source_path = getattr(self._frame, "source_path", None)
        source_filename = Path(source_path).name if source_path else "-"
        self._usaf_result_dialog = UsafResultDialog(
            measurement_image,
            rois,
            result,
            analyzed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            source_filename=source_filename,
            reference_frequency_lpmm=self.global_lp_spin.value(),
            target_mtf_percent=self.global_mtf_spin.value(),
            black_level=black_level,
            parent=self,
        )
        self.analysis_panel.show_batch_result(
            result,
            self.global_lp_spin.value(),
            self.global_mtf_spin.value(),
        )
        self._usaf_result_dialog.show()
        self._usaf_result_dialog.raise_()
        self._usaf_result_dialog.activateWindow()
        self.viewer.clear_measurement_results()
        for roi_result in result.roi_results:
            measurement = roi_result.measurement
            text = (
                f"{roi_result.chart_frequency_lpmm:.2f} lp/mm\n"
                f"MTF {measurement.mtf_at_detected_frequency_percent:.1f}%"
                + (f"\nBL {black_level}" if black_level is not None else "")
                if measurement
                else roi_result.status
            )
            self.viewer.set_roi_measurement_result(
                roi_result.roi_number,
                roi_result.status,
                text,
            )
        self.statusBar().showMessage(
            f"전체 ROI 검사: {result.overall_status} - {result.message}"
        )
        labels = {
            item.roi_number: (
                f"ROI {item.roi_number} {item.status} "
                f"MTF {item.measurement.mtf_at_detected_frequency_percent:.1f}%"
                if item.measurement is not None
                else f"ROI {item.roi_number} {item.status}"
            )
            for item in result.roi_results
        }
        result_image = render_result_overlay(
            measurement_image,
            mode="USAF",
            status=result.overall_status,
            rois=rois,
            roi_labels=labels,
            roi_statuses={item.roi_number: item.status for item in result.roi_results},
            roi_directions={
                item.roi_number: item.detected_direction
                for item in result.roi_results
            },
            center_band_width=self.usaf_band_width_spin.value() if normalized else None,
            summary_lines=(
                [
                    (
                        f"R{item.roi_number}: CTF0={item.normalization_detail['reference_ctf']*100:.2f}% "
                        f"CTFraw={item.normalization_detail['raw_ctf']*100:.2f}% "
                        f"CTFnorm={item.normalization_detail['normalized_ctf']*100:.2f}% "
                        f"MTF=pi/4*CTFnorm={item.normalization_detail['estimated_mtf']*100:.2f}%"
                    )
                    for item in result.roi_results if item.normalization_detail
                ] if normalized else None
            ),
        )
        self._save_measurement(
            mode="USAF 차트",
            image=image,
            result_image=result_image,
            result=result,
            algorithm_version="usaf-3bar-normalized-v2" if normalized else "usaf-ctf-v1",
            rois=rois,
            frame_number=int(getattr(self._frame, "frame_number", 0)),
            popup_figure=self._usaf_result_dialog.figure,
            black_level=black_level,
            measurement_input=measurement_image if normalized else None,
            calculation_text=normalized_calculation_text(result) if normalized else None,
        )

    def _start_live_roi_inspection(self) -> None:
        self._live_display_frozen = False
        self.live_resume_button.setVisible(False)
        self._live_roi_inspection = True
        self._live_pass_streak = 0
        self._live_auto_finalized = False
        self._live_frame_buffer.clear()
        self._latest_live_measurement_image = None
        self._live_value_history.clear()
        self._live_value_ema.clear()
        self.analyze_all_button.setText("실시간 ROI 검사 종료 및 결과 확정")
        self.analysis_panel.clear_batch_result()
        self._live_analysis_timer.start(self._camera_settings.inspection_interval_ms)
        self._schedule_live_roi_analysis()

    def _stop_live_roi_inspection(self) -> None:
        self._live_roi_inspection = False
        self._live_analysis_timer.stop()
        if hasattr(self, "analyze_all_button"):
            self.analyze_all_button.setText("전체 ROI 검사")

    def _freeze_latest_live_frame(self) -> None:
        if not self._camera_client.is_connected or self._latest_live_image is None:
            return
        self._live_display_frozen = True
        self.live_resume_button.setVisible(True)
        self._set_live_frame(
            self._latest_live_image,
            self._latest_live_frame_number,
            0.0,
            "ACTIVE",
            False,
        )

    def _schedule_live_roi_analysis(self) -> None:
        if not self._live_roi_inspection or self._latest_live_image is None:
            return
        if self._live_analysis_future is not None and not self._live_analysis_future.done():
            return
        if (
            self.black_level_checkbox.isChecked()
            and self._black_level_estimated is None
        ):
            self.statusBar().showMessage("Black Level Raw 추정 중: 3초 후 측정을 시작합니다.")
            return
        image = np.array(self._latest_live_image, copy=True)
        self._live_frame_buffer.append(image)
        if len(self._live_frame_buffer) >= 3:
            image = np.rint(
                np.median(np.stack(tuple(self._live_frame_buffer), axis=0), axis=0)
            ).astype(image.dtype)
        frame_number = self._latest_live_frame_number
        rois = self.viewer.roi_data()
        if not rois:
            return
        mode = self.measurement_mode_combo.currentText()
        settings = {
            "reference": self.global_lp_spin.value(),
            "target": self.global_mtf_spin.value(),
            "pitch_x": self._optical_settings.pixel_pitch_x_um,
            "pitch_y": self._optical_settings.pixel_pitch_y_um,
            "magnification": self._optical_settings.magnification,
            "tolerance": self.global_frequency_tolerance_spin.value(),
            "lsf": self.slanted_edge_v002_checkbox.isChecked(),
            "black_level": self._active_black_level(image),
            "usaf_normalized": self.usaf_normalized_checkbox.isChecked(),
            "usaf_band_width": self.usaf_band_width_spin.value(),
        }
        future = self._live_executor.submit(
            self._calculate_live_roi_values,
            image,
            rois,
            mode,
            settings,
            frame_number,
        )
        self._live_analysis_future = future
        future.add_done_callback(self._live_analysis_completed)

    @staticmethod
    def _calculate_live_roi_values(image, rois, mode, settings, frame_number=0):
        measurement_image = (
            apply_black_level(image, settings["black_level"])
            if settings.get("black_level") is not None else image
        )
        if mode == "Slanted Edge":
            result = measure_rois_slanted_edge(
                measurement_image,
                rois,
                pixel_pitch_x_um=settings["pitch_x"],
                pixel_pitch_y_um=settings["pitch_y"],
                magnification=settings["magnification"],
                reference_frequency_lpmm=settings["reference"],
                target_mtf_percent=settings["target"],
                apply_lsf_derivative_correction=settings["lsf"],
            )
        elif settings.get("usaf_normalized"):
            result = measure_rois_usaf_normalized(
                measurement_image, rois,
                reference_frequency_lpmm=settings["reference"],
                target_mtf_percent=settings["target"],
                pixel_pitch_x_um=settings["pitch_x"],
                pixel_pitch_y_um=settings["pitch_y"],
                magnification=settings["magnification"],
                pattern_frequency_tolerance_percent=settings["tolerance"],
                band_width=settings.get("usaf_band_width", 5),
            )
        else:
            result = measure_rois_mtf(
                measurement_image,
                [roi for roi in rois if roi.roi_role == "PATTERN"],
                reference_frequency_lpmm=settings["reference"],
                target_mtf_percent=settings["target"],
                pixel_pitch_x_um=settings["pitch_x"],
                pixel_pitch_y_um=settings["pitch_y"],
                magnification=settings["magnification"],
                pattern_frequency_tolerance_percent=settings["tolerance"],
            )
        return {
            "result": result,
            "image": image,
            "rois": rois,
            "mode": mode,
            "frame_number": frame_number,
            "black_level": settings.get("black_level"),
        }

    def _live_analysis_completed(self, future: Future) -> None:
        try:
            result = future.result()
        except Exception as exc:
            self._live_signals.failed.emit(str(exc))
        else:
            self._live_signals.finished.emit(result)

    @Slot(object)
    def _show_live_roi_values(self, outcome) -> None:
        if not self._live_roi_inspection:
            return
        result = outcome["result"] if isinstance(outcome, dict) else outcome
        if isinstance(outcome, dict):
            self._latest_live_measurement_image = np.array(outcome["image"], copy=True)
        for item in result.roi_results:
            if hasattr(item, "result"):
                evaluation = item.result.evaluation
                value = (
                    evaluation.mtf_at_reference_frequency_percent
                    if evaluation else None
                )
                roi_number = item.roi_number
            else:
                measurement = item.measurement
                value = (
                    measurement.mtf_at_reference_frequency_percent
                    if measurement else None
                )
                roi_number = item.roi_number
            item_status = item.result.status if hasattr(item, "result") else item.status
            text = (
                _slanted_edge_live_label(item.result, value)
                if hasattr(item, "result")
                else (f"MTF {value:.1f}%" if value is not None else "MTF -")
            )
            if isinstance(outcome, dict) and outcome.get("black_level") is not None:
                text += f"\nBL {outcome['black_level']}"
            self.viewer.set_roi_measurement_result(roi_number, item_status, text)

        if not (
            isinstance(outcome, dict)
            and outcome.get("mode") == "Slanted Edge"
            and self.live_auto_result_checkbox.isChecked()
            and not self._live_auto_finalized
        ):
            return
        if result.overall_status == "PASS":
            self._live_pass_streak += 1
        else:
            self._live_pass_streak = 0
        if self._live_pass_streak < 2:
            self.statusBar().showMessage(
                f"전체 ROI PASS 확인 {self._live_pass_streak}/2"
            )
            return

        self._live_auto_finalized = True
        self._stop_live_roi_inspection()
        self._live_display_frozen = True
        self.live_resume_button.setVisible(True)
        self._set_live_frame(
            outcome["image"],
            outcome["frame_number"],
            0.0,
            "ACTIVE",
            False,
        )
        self._present_slanted_edge_result(
            result,
            outcome["rois"],
            outcome["image"],
            outcome["frame_number"],
            outcome.get("black_level"),
        )

    @Slot(str)
    def _show_live_roi_error(self, message: str) -> None:
        self.statusBar().showMessage(f"실시간 ROI 검사 오류: {message}")

    def _is_slanted_edge_mode(self) -> bool:
        return self.measurement_mode_combo.currentText() == "Slanted Edge"

    def _is_usaf_mode(self) -> bool:
        return self.measurement_mode_combo.currentText() == "USAF 차트"

    def _slanted_edge_method_changed(self, checked: bool) -> None:
        self.viewer.clear_measurement_results()
        if hasattr(self, "analysis_panel"):
            self.analysis_panel.clear_batch_result()
        mode = "V0.0.2" if checked else "V0.0.1 호환"
        self.statusBar().showMessage(f"Slanted Edge 계산 방식: {mode}")

    def _is_ri_mode(self) -> bool:
        return self.measurement_mode_combo.currentText() == "RI"

    def _is_distortion_mode(self) -> bool:
        return self.measurement_mode_combo.currentText() == "Distortion"

    def _roi_guide_changed(self, checked: bool) -> None:
        roi_mode = not (self._is_ri_mode() or self._is_distortion_mode())
        self.viewer.set_roi_guide_enabled(bool(checked) and roi_mode)

    def _measurement_mode_changed(self, *_args) -> None:
        self._stop_live_roi_inspection()
        self._roi_refresh_timer.stop()
        self.viewer.clear_usaf_center_guides()
        slanted_edge = self._is_slanted_edge_mode()
        ri_mode = self._is_ri_mode()
        distortion_mode = self._is_distortion_mode()
        self.viewer.clear_measurement_results()
        self.viewer.clear_ri_grid()
        self.viewer.set_roi_drawing_enabled(not (ri_mode or distortion_mode))
        self.analysis_panel.clear_batch_result()
        self._update_measurement_mode_ui()
        if distortion_mode:
            self.statusBar().showMessage("측정 모드: Distortion")
            return
        mode = "RI" if ri_mode else "Slanted Edge" if slanted_edge else "USAF 차트"
        self.statusBar().showMessage(f"측정 모드: {mode}")

    def _update_measurement_mode_ui(self) -> None:
        slanted_edge = self._is_slanted_edge_mode()
        ri_mode = self._is_ri_mode()
        distortion_mode = self._is_distortion_mode()
        mtf_mode = not (ri_mode or distortion_mode)
        self.viewer.set_automatic_minimum_roi_size(
            SLANTED_EDGE_MINIMUM_ROI_SIZE if slanted_edge else None
        )
        self.viewer.set_usaf_line_mode(
            self._is_usaf_mode() and self.usaf_normalized_checkbox.isChecked(),
            self.usaf_band_width_spin.value(),
        )
        self.live_auto_result_checkbox.setVisible(slanted_edge)
        self.global_form.setRowVisible(self.global_lp_spin, mtf_mode)
        self.global_form.setRowVisible(self.global_mtf_spin, mtf_mode)
        self.global_form.setRowVisible(
            self.slanted_edge_v002_checkbox, slanted_edge
        )
        self.global_form.setRowVisible(self.black_level_widget, mtf_mode)
        self.global_form.setRowVisible(
            self.usaf_normalized_widget, not slanted_edge and mtf_mode
        )
        self.global_form.setRowVisible(
            self.global_frequency_tolerance_spin,
            not slanted_edge and mtf_mode,
        )
        self.global_form.setRowVisible(self.ri_minimum_spin, ri_mode)
        self.global_form.setRowVisible(
            self.distortion_limit_spin, distortion_mode
        )
        roi_mode = not (ri_mode or distortion_mode)
        self.global_form.setRowVisible(self.roi_guide_widget, roi_mode)
        self.viewer.set_roi_guide_enabled(
            roi_mode and self.roi_guide_on_radio.isChecked()
        )
        self.roi_count_label.setVisible(roi_mode)
        self.roi_help_label.setVisible(roi_mode)
        self.clear_roi_button.setVisible(roi_mode)
        self.save_roi_button.setVisible(roi_mode)
        self.load_roi_button.setVisible(roi_mode)
        self._refresh_usaf_guides()

    def _analyze_distortion(self) -> None:
        assert self._frame is not None
        if self._distortion_thread is not None:
            self.statusBar().showMessage("Distortion 분석이 이미 진행 중입니다.")
            return
        self.statusBar().showMessage("Distortion: 체커보드 자동 검출 중...")
        self.analyze_all_button.setEnabled(False)
        self._distortion_analysis_image = np.array(self._frame.image, copy=True)
        self._distortion_analysis_frame_number = int(
            getattr(self._frame, "frame_number", 0)
        )
        self._distortion_thread = QThread(self)
        self._distortion_worker = _DistortionWorker(
            self._distortion_analysis_image
        )
        self._distortion_worker.moveToThread(self._distortion_thread)
        self._distortion_thread.started.connect(self._distortion_worker.run)
        self._distortion_worker.finished.connect(self._show_distortion_result)
        self._distortion_worker.finished.connect(self._distortion_thread.quit)
        self._distortion_worker.finished.connect(self._distortion_worker.deleteLater)
        self._distortion_worker.failed.connect(self._distortion_analysis_failed)
        self._distortion_worker.failed.connect(self._distortion_thread.quit)
        self._distortion_worker.failed.connect(self._distortion_worker.deleteLater)
        self._distortion_thread.finished.connect(
            self._distortion_analysis_finished
        )
        self._distortion_thread.start()

    @Slot(object)
    def _show_distortion_result(self, result) -> None:
        image = (
            self._distortion_analysis_image
            if self._distortion_analysis_image is not None
            else np.array(self._frame.image, copy=True)
        )
        limit = self.distortion_limit_spin.value()
        self.analysis_panel.show_distortion_result(result, limit)
        if self._distortion_result_dialog is not None:
            self._distortion_result_dialog.close()
        analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        source_path = getattr(self._frame, "source_path", None)
        source_filename = Path(source_path).name if source_path else "-"
        self._distortion_result_dialog = DistortionResultDialog(
            image,
            result,
            analyzed_at=analyzed_at,
            source_filename=source_filename,
            limit_percent=limit,
            parent=self,
        )
        self._distortion_result_dialog.show()
        self._distortion_result_dialog.raise_()
        self._distortion_result_dialog.activateWindow()
        if result.smia_tv_distortion_percent is None:
            judgment = "INVALID"
            value = result.message
        else:
            judgment = (
                "PASS"
                if abs(result.smia_tv_distortion_percent) <= limit
                else "FAIL"
            )
            value = (
                f"{result.smia_tv_distortion_percent:+.3f}% "
                f"{result.distortion_type} | 기준 ≤ {limit:.2f}%"
            )
        self.statusBar().showMessage(f"Distortion {judgment} | {value}")
        result_image = render_result_overlay(
            image,
            mode="Distortion",
            status=judgment,
            detected_points=result.detected_points,
            fitted_points=result.fitted_points,
            rejected_points=result.rejected_points,
            center=result.distortion_center,
        )
        self._save_measurement(
            mode="Distortion",
            image=image,
            result_image=result_image,
            result={"measurement": result, "judgment": judgment},
            algorithm_version="smia-tv-distortion-v1",
            frame_number=self._distortion_analysis_frame_number,
            popup_figure=self._distortion_result_dialog.figure,
        )
        if judgment == "INVALID":
            QMessageBox.warning(
                self,
                "Distortion 분석 불가",
                f"Frame: {self._distortion_analysis_frame_number}\n"
                f"원인: {result.message}\n\n"
                "체커보드 위치, 초점 및 영상 밝기를 확인해 주세요.",
            )

    @Slot(str)
    def _distortion_analysis_failed(self, message: str) -> None:
        QMessageBox.critical(
            self,
            "Distortion 분석 오류",
            f"Distortion 분석 중 예상하지 못한 오류가 발생했습니다.\n{message}",
        )
        self.statusBar().showMessage(f"Distortion 분석 오류: {message}")

    @Slot()
    def _distortion_analysis_finished(self) -> None:
        if self._distortion_thread is not None:
            self._distortion_thread.deleteLater()
        self._distortion_thread = None
        self._distortion_worker = None
        self._distortion_analysis_image = None
        self.analyze_all_button.setEnabled(True)

    def _analyze_ri(self) -> None:
        assert self._frame is not None
        image = np.array(self._frame.image, copy=True)
        try:
            result = measure_grid_relative_illumination(
                image,
                rows=25,
                columns=33,
                inner_fraction=0.5,
            )
        except ValueError as exc:
            QMessageBox.critical(self, "RI 분석 오류", str(exc))
            self.statusBar().showMessage(f"RI 분석: INVALID - {exc}")
            return

        evaluation = evaluate_minimum_ri(
            result,
            self.ri_minimum_spin.value(),
        )
        self.analysis_panel.show_ri_result(result, evaluation)
        if self._ri_contour_dialog is not None:
            self._ri_contour_dialog.close()
        analyzed_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        source_path = getattr(self._frame, "source_path", None)
        source_filename = Path(source_path).name if source_path else "-"
        self._ri_contour_dialog = RiContourDialog(
            result,
            evaluation=evaluation,
            analyzed_at=analyzed_at,
            source_filename=source_filename,
            parent=self,
        )
        self._ri_contour_dialog.show()
        self._ri_contour_dialog.raise_()
        self._ri_contour_dialog.activateWindow()
        cell_map = {(cell.row, cell.column): cell for cell in result.cells}
        overlay_positions = [
            (0, 0),
            (0, result.columns // 2),
            (0, result.columns - 1),
            (result.rows // 2, 0),
            (result.center_row, result.center_column),
            (result.rows // 2, result.columns - 1),
            (result.rows - 1, 0),
            (result.rows - 1, result.columns // 2),
            (result.rows - 1, result.columns - 1),
        ]
        grid_items = []
        for position in overlay_positions:
            cell = cell_map[position]
            if cell.region_type == "CENTER":
                color = QColor("#00e676")
            elif cell.relative_percent < 70:
                color = QColor("#ff1744")
            elif cell.relative_percent < 85:
                color = QColor("#ffab00")
            else:
                color = QColor("#40c4ff")
            grid_items.append(
                (
                    cell.roi,
                    f"R{cell.row + 1}C{cell.column + 1}\n"
                    f"{cell.relative_percent:.1f}%",
                    color,
                )
            )
        self.viewer.show_ri_grid(grid_items)
        self.statusBar().showMessage(
            f"RI {evaluation.status} | 최소 {result.minimum_percent:.2f}% "
            f"(R{result.minimum_position[0] + 1}, "
            f"C{result.minimum_position[1] + 1}) | "
            f"기준 {evaluation.minimum_required_percent:.2f}%"
        )
        archive_cells = []
        for roi, label, _color in grid_items:
            row_text = label.split("\n", 1)[0]
            row = int(row_text.split("C", 1)[0][1:]) - 1
            column = int(row_text.split("C", 1)[1]) - 1
            cell = cell_map[(row, column)]
            level = (
                "CENTER" if cell.region_type == "CENTER"
                else "LOW" if cell.relative_percent < 70
                else "MID" if cell.relative_percent < 85
                else "OK"
            )
            archive_cells.append((roi, label.replace("\n", " "), level))
        result_image = render_result_overlay(
            image,
            mode="RI",
            status=evaluation.status,
            ri_cells=archive_cells,
        )
        self._save_measurement(
            mode="RI",
            image=image,
            result_image=result_image,
            result={"measurement": result, "evaluation": evaluation},
            algorithm_version="ri-grid-v1",
            frame_number=int(getattr(self._frame, "frame_number", 0)),
            popup_figure=self._ri_contour_dialog.figure,
        )

    def _analyze_selected_slanted_edge(self, item) -> None:
        assert self._frame is not None
        from inspection import extract_roi

        black_level = self._active_black_level(self._frame.image)
        measurement_image = self._measurement_image(
            self._frame.image, black_level
        )
        result = measure_slanted_edge(
            extract_roi(measurement_image, item.to_data()),
            self._optical_settings.pixel_pitch_x_um,
            self._optical_settings.pixel_pitch_y_um,
            self._optical_settings.magnification,
            self.global_lp_spin.value(),
            self.global_mtf_spin.value(),
            apply_lsf_derivative_correction=(
                self.slanted_edge_v002_checkbox.isChecked()
            ),
        )
        self.analysis_panel.show_slanted_edge_result(result)
        evaluation = result.evaluation
        text = (
            f"MTF@{self.global_lp_spin.value():.1f}: "
            f"{evaluation.mtf_at_reference_frequency_percent:.1f}%"
            if evaluation
            and evaluation.mtf_at_reference_frequency_percent is not None
            else result.status
        )
        if black_level is not None:
            text += f"\nBL {black_level}"
        self.viewer.set_roi_measurement_result(
            item.data.number,
            result.status,
            text,
        )
        self.statusBar().showMessage(
            f"{item.data.name} Slanted Edge: {result.status} - {result.message}"
        )

    def _analyze_all_slanted_edge(self, rois: list[RoiData]) -> None:
        assert self._frame is not None
        image = np.array(self._frame.image, copy=True)
        black_level = self._active_black_level(image)
        measurement_image = self._measurement_image(image, black_level)
        result = measure_rois_slanted_edge(
            measurement_image,
            rois,
            pixel_pitch_x_um=self._optical_settings.pixel_pitch_x_um,
            pixel_pitch_y_um=self._optical_settings.pixel_pitch_y_um,
            magnification=self._optical_settings.magnification,
            reference_frequency_lpmm=self.global_lp_spin.value(),
            target_mtf_percent=self.global_mtf_spin.value(),
            apply_lsf_derivative_correction=(
                self.slanted_edge_v002_checkbox.isChecked()
            ),
        )
        self._present_slanted_edge_result(
            result,
            rois,
            image,
            int(getattr(self._frame, "frame_number", 0)),
            black_level,
        )

    def _present_slanted_edge_result(
        self,
        result,
        rois: list[RoiData],
        image: np.ndarray,
        frame_number: int,
        black_level: int | None = None,
    ) -> None:
        self.analysis_panel.show_slanted_edge_batch_result(
            result,
            self.global_lp_spin.value(),
            self.global_mtf_spin.value(),
        )
        if self._slanted_edge_curve_dialog is not None:
            self._slanted_edge_curve_dialog.close()
        source_path = getattr(self._frame, "source_path", None)
        source_filename = Path(source_path).name if source_path else "-"
        self._slanted_edge_curve_dialog = SlantedEdgeCurveDialog(
            result,
            reference_frequency_lpmm=self.global_lp_spin.value(),
            target_mtf_percent=self.global_mtf_spin.value(),
            analyzed_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            source_filename=source_filename,
            parent=self,
        )
        self._slanted_edge_curve_dialog.show()
        self._slanted_edge_curve_dialog.raise_()
        self._slanted_edge_curve_dialog.activateWindow()
        self.viewer.clear_measurement_results()
        for item in result.roi_results:
            evaluation = item.result.evaluation
            text = (
                f"MTF@{self.global_lp_spin.value():.1f}: "
                f"{evaluation.mtf_at_reference_frequency_percent:.1f}%"
                if evaluation
                and evaluation.mtf_at_reference_frequency_percent is not None
                else item.result.status
            )
            if black_level is not None:
                text += f"\nBL {black_level}"
            self.viewer.set_roi_measurement_result(
                item.roi_number,
                item.result.status,
                text,
            )
        self.statusBar().showMessage(
            f"전체 Slanted Edge 검사: {result.overall_status} - {result.message}"
        )
        labels: dict[int, str] = {}
        for item in result.roi_results:
            evaluation = item.result.evaluation
            value = (
                evaluation.mtf_at_reference_frequency_percent
                if evaluation is not None else None
            )
            labels[item.roi_number] = (
                f"ROI {item.roi_number} {item.result.status} "
                f"MTF {value:.1f}%" if value is not None
                else f"ROI {item.roi_number} {item.result.status}"
            )
        result_image = render_result_overlay(
            self._measurement_image(image, black_level),
            mode="Slanted Edge",
            status=result.overall_status,
            rois=rois,
            roi_labels=labels,
        )
        self._save_measurement(
            mode="Slanted Edge",
            image=image,
            result_image=result_image,
            result=result,
            algorithm_version=(
                "slanted-edge-v0.0.2"
                if result.lsf_derivative_correction_applied
                else "slanted-edge-v0.0.1-compatible"
            ),
            rois=rois,
            frame_number=frame_number,
            popup_figure=self._slanted_edge_curve_dialog.figure,
            black_level=black_level,
        )

    def _update_info(self, frame: ImageFrame) -> None:
        source = (
            "Camera Link 실시간 입력"
            if frame.source_type == "camera"
            else str(frame.source_path)
        )
        lines = [
            f"입력: {source}",
            f"해상도: {frame.width} × {frame.height}",
            f"Bit depth: {frame.bit_depth}",
            f"채널: {frame.channels}",
            f"데이터 타입: {frame.dtype_name}",
            f"최솟값: {frame.minimum}",
            f"최댓값: {frame.maximum}",
            f"TIFF 페이지 수: {frame.page_count}",
        ]
        compression = frame.metadata.get("compression")
        if compression:
            lines.append(f"압축 방식: {compression}")
        self.info_view.setPlainText("\n".join(lines))

    def closeEvent(self, event) -> None:  # noqa: N802 - Qt API
        self._stop_live_roi_inspection()
        self._camera_client.close()
        self._live_executor.shutdown(wait=False, cancel_futures=True)
        super().closeEvent(event)
