"""GenMix Pro Audio Library Browser: Sortable numeric/Camelot columns, drag-to-deck,
in-place row updates, right-click context menu, error tooltips, and empty-state guidance."""

from __future__ import annotations

import os
import subprocess
import sys
from typing import Dict, List, Optional
from PyQt6.QtCore import QItemSelectionModel, QMimeData, QThread, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QColor, QDesktopServices, QDrag, QFont, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..ai.camelot import parse_camelot
from ..audio.audio_io import is_supported_audio
from ..audio.demo_generator import GENRE_PRESETS
from ..audio.yue2_generator import (
    YUE2_GENRE_STYLES,
    YuE2CancelledError,
    detect_yue2_model_dir,
    download_yue2_models,
    get_default_yue2_download_dir,
    is_onnxruntime_available,
    validate_yue2_model_dir,
)
from ..models import FILE_DIALOG_FILTER, TrackInfo


class _YuE2DownloadWorker(QThread):
    """Background worker downloading mrfakename/YuE2-3B-ONNX weights with resume support."""

    progress = pyqtSignal(float, str)  # (pct, detail)
    finishedDir = pyqtSignal(str)
    cancelled = pyqtSignal()
    failed = pyqtSignal(str)

    def __init__(self, dest_dir: str) -> None:
        super().__init__()
        self.dest_dir = dest_dir
        self._cancel = False
        self._sessions: list = []

    def request_cancel(self) -> None:
        self._cancel = True
        for sess in list(self._sessions):
            try:
                sess.close()
            except Exception:
                pass

    def run(self) -> None:
        try:
            final_dir = download_yue2_models(
                dest_dir=self.dest_dir,
                progress_cb=lambda pct, msg: self.progress.emit(pct, msg),
                cancel_check=lambda: self._cancel,
                session_out=self._sessions,
            )
            self.finishedDir.emit(final_dir)
        except YuE2CancelledError:
            self.cancelled.emit()
        except Exception as exc:
            if self._cancel:
                self.cancelled.emit()
            else:
                self.failed.emit(str(exc))


# Keeps still-finishing download threads alive if the dialog closes mid-abort (prevents PyQt6 abort).
_ORPHANED_DL_WORKERS: List[QThread] = []


def _cleanup_orphaned_dl_worker(w: QThread) -> None:
    if w in _ORPHANED_DL_WORKERS:
        _ORPHANED_DL_WORKERS.remove(w)
    w.deleteLater()


class GenerateWavsDialog(QDialog):
    """Dialog to generate WAV tracks via YuE2-3B-ONNX neural engine or Fast Offline Synth."""

    def __init__(
        self,
        default_dir: str,
        default_model_dir: str = "",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Generate WAVs — YuE2-3B AI & Offline Synth")
        self.setMinimumWidth(540)
        self._default_dir = default_dir
        self._ort_ok, self._ort_eps = is_onnxruntime_available()
        self._detected_model_dir = detect_yue2_model_dir(default_model_dir) or default_model_dir
        self._dl_worker: Optional[_YuE2DownloadWorker] = None
        self._live_dl_workers: List[_YuE2DownloadWorker] = []
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        self.desc_lbl = QLabel("")
        self.desc_lbl.setWordWrap(True)
        self.desc_lbl.setStyleSheet("color: #A3B3C9; font-size: 11px;")
        lay.addWidget(self.desc_lbl)

        form = QFormLayout()
        form.setSpacing(8)

        # Engine selector
        self.engine_combo = QComboBox()
        self.engine_combo.addItem("YuE2-3B AI Neural Model (Local ONNX Engine)", "yue2")
        self.engine_combo.addItem("Fast Offline Synth (Instant Beatgrid Test Tracks)", "synth")
        self.engine_combo.currentIndexChanged.connect(self._on_engine_changed)
        form.addRow("Engine:", self.engine_combo)

        # YuE2 Model folder row + Download button + live validation badge & progress bar
        self._model_widget = QWidget()
        mw_lay = QVBoxLayout(self._model_widget)
        mw_lay.setContentsMargins(0, 0, 0, 0)
        mw_lay.setSpacing(4)
        mrow = QHBoxLayout()
        mrow.setSpacing(4)
        self.model_dir_edit = QLineEdit(self._detected_model_dir)
        self.model_dir_edit.setPlaceholderText(get_default_yue2_download_dir())
        self.model_dir_edit.textChanged.connect(self._refresh_model_status)
        mrow.addWidget(self.model_dir_edit, 1)
        self.model_browse_btn = QPushButton("Browse…")
        self.model_browse_btn.clicked.connect(self._pick_model_dir)
        mrow.addWidget(self.model_browse_btn)
        self.model_dl_btn = QPushButton("Download (~2.1 GB)")
        self.model_dl_btn.setStyleSheet("border-color: #00D4FF; color: #9CF2FF; font-weight: 600;")
        self.model_dl_btn.setToolTip(
            "Download mrfakename/YuE2-3B-ONNX weights (~2.1 GB, CC BY-NC 4.0) directly from Hugging Face"
        )
        self.model_dl_btn.clicked.connect(self._on_download_models_clicked)
        mrow.addWidget(self.model_dl_btn)
        mw_lay.addLayout(mrow)
        self.dl_progress = QProgressBar()
        self.dl_progress.setRange(0, 100)
        self.dl_progress.setValue(0)
        self.dl_progress.setFixedHeight(14)
        self.dl_progress.setVisible(False)
        mw_lay.addWidget(self.dl_progress)
        self.model_status_lbl = QLabel("")
        self.model_status_lbl.setWordWrap(True)
        self.model_status_lbl.setStyleSheet("font-size: 10px;")
        mw_lay.addWidget(self.model_status_lbl)
        self._model_row_label = QLabel("YuE2 Models:")
        form.addRow(self._model_row_label, self._model_widget)

        # Genre combo (populated dynamically per engine)
        self.genre_combo = QComboBox()
        self.genre_combo.currentIndexChanged.connect(self._on_genre_changed)
        form.addRow("Genre:", self.genre_combo)

        # YuE2 Custom Style prompt
        self.style_edit = QLineEdit()
        self.style_edit.setPlaceholderText("Optional: override style tags (blank = auto-varied per track)")
        self._style_row_label = QLabel("Style Tags:")
        form.addRow(self._style_row_label, self.style_edit)

        # YuE2 Instrumental toggle + optional lyrics
        self._lyrics_widget = QWidget()
        ly_lay = QVBoxLayout(self._lyrics_widget)
        ly_lay.setContentsMargins(0, 0, 0, 0)
        ly_lay.setSpacing(4)
        self.instrumental_chk = QCheckBox("Instrumental only (no vocals — ideal for club/DJ mixing)")
        self.instrumental_chk.setChecked(True)
        self.instrumental_chk.toggled.connect(self._on_instrumental_toggled)
        ly_lay.addWidget(self.instrumental_chk)
        self.lyrics_edit = QPlainTextEdit()
        self.lyrics_edit.setPlaceholderText("[Verse]\nEnter lyrics here if Instrumental is unchecked…\n\n[Chorus]\n…")
        self.lyrics_edit.setFixedHeight(68)
        self.lyrics_edit.setVisible(False)
        ly_lay.addWidget(self.lyrics_edit)
        self._lyrics_row_label = QLabel("Vocals / Lyrics:")
        form.addRow(self._lyrics_row_label, self._lyrics_widget)

        # YuE2 Quality row (Score Mode + ODE steps)
        self._qual_widget = QWidget()
        qrow = QHBoxLayout(self._qual_widget)
        qrow.setContentsMargins(0, 0, 0, 0)
        qrow.setSpacing(6)
        self.score_combo = QComboBox()
        self.score_combo.addItem("Full Chord + Melody Plan (Recommended · Musical Structure)", "full")
        self.score_combo.addItem("Melody Score Plan", "melody")
        self.score_combo.addItem("Direct Audio (Fastest · No ABC Plan)", "off")
        qrow.addWidget(self.score_combo, 1)
        self.steps_combo = QComboBox()
        self.steps_combo.addItem("8 steps (Fast)", 8)
        self.steps_combo.addItem("12 steps (Balanced)", 12)
        self.steps_combo.addItem("16 steps (High)", 16)
        self.steps_combo.addItem("32 steps (Studio)", 32)
        self.steps_combo.setCurrentIndex(1)
        qrow.addWidget(self.steps_combo)
        self._qual_row_label = QLabel("Quality:")
        form.addRow(self._qual_row_label, self._qual_widget)

        # Length quick presets + Minutes/Seconds spinboxes
        len_box = QVBoxLayout()
        len_box.setSpacing(4)
        presets_row = QHBoxLayout()
        presets_row.setSpacing(4)
        for lbl, m, s in [("0:30", 0, 30), ("0:45", 0, 45), ("1:00", 1, 0), ("1:30", 1, 30), ("2:30", 2, 30), ("3:30", 3, 30)]:
            b = QPushButton(lbl)
            b.setStyleSheet("font-size: 10px; padding: 2px 6px;")
            b.clicked.connect(lambda _c, mm=m, ss=s: self._set_length(mm, ss))
            presets_row.addWidget(b)
        len_box.addLayout(presets_row)

        time_row = QHBoxLayout()
        time_row.setSpacing(6)
        self.min_spin = QSpinBox()
        self.min_spin.setRange(0, 10)
        self.min_spin.setValue(0)
        self.min_spin.setSuffix(" min")
        time_row.addWidget(self.min_spin)

        self.sec_spin = QSpinBox()
        self.sec_spin.setRange(0, 59)
        self.sec_spin.setValue(45)
        self.sec_spin.setSuffix(" sec")
        time_row.addWidget(self.sec_spin)
        time_row.addStretch(1)
        len_box.addLayout(time_row)
        form.addRow("Track Length:", len_box)

        self.count_spin = QSpinBox()
        self.count_spin.setRange(1, 8)
        self.count_spin.setValue(1)
        self.count_spin.setSuffix(" track(s)")
        form.addRow("Track Count:", self.count_spin)

        dir_row = QHBoxLayout()
        dir_row.setSpacing(4)
        self.dir_edit = QLineEdit(self._default_dir)
        dir_row.addWidget(self.dir_edit, 1)
        browse_btn = QPushButton("Browse…")
        browse_btn.clicked.connect(self._pick_dir)
        dir_row.addWidget(browse_btn)
        form.addRow("Output Folder:", dir_row)

        self.autoload_chk = QCheckBox("Auto-load into empty decks only (never stops playing tracks)")
        self.autoload_chk.setChecked(True)
        form.addRow("", self.autoload_chk)

        self.queue_chk = QCheckBox("Append generated tracks to AI Auto-Mix Queue")
        self.queue_chk.setChecked(False)
        form.addRow("", self.queue_chk)

        lay.addLayout(form)

        self.license_lbl = QLabel(
            "Reuses your local YuE2-3B-ONNX weights (CC BY-NC 4.0, non-commercial use). "
            "Generates in the background without interrupting live playback."
        )
        self.license_lbl.setWordWrap(True)
        self.license_lbl.setStyleSheet("color: #7D8EA8; font-size: 10px;")
        lay.addWidget(self.license_lbl)

        self._buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        self._ok_btn = self._buttons.button(QDialogButtonBox.StandardButton.Ok)
        if self._ok_btn:
            self._ok_btn.setText("Generate WAVs")
            self._ok_btn.setStyleSheet("border-color: #00E676; color: #A7FFDA;")
        self._buttons.accepted.connect(self.accept)
        self._buttons.rejected.connect(self.reject)
        lay.addWidget(self._buttons)

        # Default to YuE2 if models + onnxruntime are ready; otherwise default to Fast Synth
        model_ready, _ = validate_yue2_model_dir(self._detected_model_dir)
        if self._ort_ok and model_ready:
            self.engine_combo.setCurrentIndex(0)
        else:
            self.engine_combo.setCurrentIndex(1)
        self._on_engine_changed()

    def _on_engine_changed(self) -> None:
        is_yue2 = self.engine_combo.currentData() == "yue2"
        for w in (
            self._model_row_label,
            self._model_widget,
            self._style_row_label,
            self.style_edit,
            self._lyrics_row_label,
            self._lyrics_widget,
            self._qual_row_label,
            self._qual_widget,
            self.license_lbl,
        ):
            w.setVisible(is_yue2)

        self.genre_combo.blockSignals(True)
        self.genre_combo.clear()
        if is_yue2:
            self.desc_lbl.setText(
                "Generate full neural stereo 48 kHz WAV songs using local YuE2-3B-ONNX "
                "models with rich melodies, drums, vocals/instrumentals, and distinct styles."
            )
            for g_name in YUE2_GENRE_STYLES.keys():
                self.genre_combo.addItem(g_name, g_name)
            self.genre_combo.addItem("Custom Style", "Custom Style")
            self.min_spin.setRange(0, 4)
            if self.min_spin.value() == 2 and self.sec_spin.value() == 30:
                self._set_length(0, 45)
            self.count_spin.setRange(1, 4)
            self.count_spin.setValue(1)
        else:
            self.desc_lbl.setText(
                "Instantly synthesize beatgrid-locked 44.1 kHz electronic test WAV tracks "
                "in ~1 second using the built-in offline procedural synth."
            )
            for g_name, cfg in GENRE_PRESETS.items():
                bpm_min = int(min(cfg["bpms"]))
                bpm_max = int(max(cfg["bpms"]))
                self.genre_combo.addItem(f"{g_name}  ({bpm_min}–{bpm_max} BPM)", g_name)
            self.min_spin.setRange(0, 10)
            if self.min_spin.value() == 0 and self.sec_spin.value() == 45:
                self._set_length(2, 30)
            self.count_spin.setRange(1, 8)
            self.count_spin.setValue(4)
        self.genre_combo.blockSignals(False)
        self._on_genre_changed()
        self._refresh_model_status()
        self.adjustSize()

    def _on_genre_changed(self) -> None:
        if self.engine_combo.currentData() != "yue2":
            return
        g = str(self.genre_combo.currentData() or "")
        variants = YUE2_GENRE_STYLES.get(g)
        if variants:
            self.style_edit.setPlaceholderText(f"Auto-varied (e.g. {variants[0][:68]}…)")
        else:
            self.style_edit.setPlaceholderText("Enter style tags: e.g. melodic house, 124 bpm, warm synth, punchy kick")

    def _on_instrumental_toggled(self, checked: bool) -> None:
        self.lyrics_edit.setVisible(not checked)
        self.adjustSize()

    def _refresh_model_status(self) -> None:
        is_yue2 = self.engine_combo.currentData() == "yue2"
        downloading = self._dl_worker is not None and self._dl_worker.isRunning()
        if not is_yue2:
            if self._ok_btn:
                self._ok_btn.setEnabled(not downloading)
            return
        if downloading:
            if self._ok_btn:
                self._ok_btn.setEnabled(False)
            self.model_dl_btn.setVisible(True)
            return
        if not self._ort_ok:
            self.model_status_lbl.setText("✗ onnxruntime is not installed in this Python environment.")
            self.model_status_lbl.setStyleSheet("color: #FF5252; font-size: 10px;")
            self.model_dl_btn.setVisible(False)
            if self._ok_btn:
                self._ok_btn.setEnabled(False)
            return
        mdir = self.model_dir_edit.text().strip()
        ok, missing = validate_yue2_model_dir(mdir)
        if ok:
            gpu = "Exact CPU AR/NAR + DirectML VAE" if "DmlExecutionProvider" in self._ort_eps else "Exact CPU"
            self.model_status_lbl.setText(f"✓ YuE2-3B-ONNX models ready ({gpu})")
            self.model_status_lbl.setStyleSheet("color: #00E676; font-size: 10px; font-weight: 600;")
            self.model_dl_btn.setVisible(False)
            if self._ok_btn:
                self._ok_btn.setEnabled(True)
        else:
            preview = ", ".join(missing[:3])
            more = f" (+{len(missing) - 3} more)" if len(missing) > 3 else ""
            self.model_status_lbl.setText(
                f"⚠ YuE2 weights not found (missing: {preview}{more}). Click 'Download (~2.1 GB)' or 'Browse…'"
            )
            self.model_status_lbl.setStyleSheet("color: #FFB74D; font-size: 10px;")
            self.model_dl_btn.setVisible(True)
            self.model_dl_btn.setEnabled(True)
            self.model_dl_btn.setText("Download (~2.1 GB)")
            if self._ok_btn:
                self._ok_btn.setEnabled(False)

    def _on_download_models_clicked(self) -> None:
        if self._dl_worker is not None and self._dl_worker.isRunning():
            self._dl_worker.request_cancel()
            self.model_dl_btn.setEnabled(False)
            self.model_dl_btn.setText("Cancelling…")
            self.model_status_lbl.setText("Cancelling download (progress is saved for resume)…")
            return

        dest = self.model_dir_edit.text().strip() or get_default_yue2_download_dir()
        reply = QMessageBox.question(
            self,
            "Download YuE2-3B-ONNX Weights (~2.1 GB)",
            f"Download the YuE2-3B + YuE2-Vae ONNX model weights (~2.1 GB, 14 files) from Hugging Face?\n\n"
            f"Destination folder:\n{dest}\n\n"
            f"License: CC BY-NC 4.0 (non-commercial use only; credits m-a-p/YuE2-3B & mrfakename).\n"
            f"Downloads support automatic resume if interrupted.",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.Cancel,
            QMessageBox.StandardButton.Yes,
        )
        if reply != QMessageBox.StandardButton.Yes:
            return

        self.model_dir_edit.setText(dest)
        self.model_dir_edit.setEnabled(False)
        self.model_browse_btn.setEnabled(False)
        self.engine_combo.setEnabled(False)
        if self._ok_btn:
            self._ok_btn.setEnabled(False)
        self.model_dl_btn.setText("Cancel Download")
        self.dl_progress.setValue(0)
        self.dl_progress.setVisible(True)
        self.model_status_lbl.setText("Connecting to Hugging Face (mrfakename/YuE2-3B-ONNX)…")
        self.model_status_lbl.setStyleSheet("color: #00D4FF; font-size: 10px;")
        self.adjustSize()

        w = _YuE2DownloadWorker(dest)
        self._dl_worker = w
        self._live_dl_workers.append(w)
        w.progress.connect(self._on_dl_progress)
        w.finishedDir.connect(self._on_dl_finished)
        w.cancelled.connect(self._on_dl_cancelled)
        w.failed.connect(self._on_dl_failed)
        w.finished.connect(lambda worker=w: self._retire_dl_worker(worker))
        w.start()

    def _retire_dl_worker(self, w: _YuE2DownloadWorker) -> None:
        if w in self._live_dl_workers:
            self._live_dl_workers.remove(w)
        if self._dl_worker is w:
            self._dl_worker = None
        w.deleteLater()

    def _finish_dl_ui_reset(self) -> None:
        self.model_dir_edit.setEnabled(True)
        self.model_browse_btn.setEnabled(True)
        self.engine_combo.setEnabled(True)
        self.dl_progress.setVisible(False)
        self._dl_worker = None
        self.adjustSize()

    def _on_dl_progress(self, pct: float, detail: str) -> None:
        self.dl_progress.setValue(int(pct))
        self.model_status_lbl.setText(detail)

    def _on_dl_finished(self, final_dir: str) -> None:
        self._finish_dl_ui_reset()
        self.model_dir_edit.setText(final_dir)
        self._refresh_model_status()

    def _on_dl_cancelled(self) -> None:
        self._finish_dl_ui_reset()
        self._refresh_model_status()
        self.model_status_lbl.setText("Download paused/cancelled. Click 'Download (~2.1 GB)' anytime to resume.")
        self.model_status_lbl.setStyleSheet("color: #FFB74D; font-size: 10px;")

    def _on_dl_failed(self, err: str) -> None:
        self._finish_dl_ui_reset()
        self._refresh_model_status()
        self.model_status_lbl.setText(f"✗ Download failed: {err}")
        self.model_status_lbl.setStyleSheet("color: #FF5252; font-size: 10px;")

    def _stop_dl_workers(self) -> None:
        for w in list(self._live_dl_workers):
            if w.isRunning():
                w.request_cancel()
                if not w.wait(4000):
                    # Detach dialog slots and keep worker alive in module list until socket finishes
                    for sig in (w.progress, w.finishedDir, w.cancelled, w.failed, w.finished):
                        try:
                            sig.disconnect()
                        except Exception:
                            pass
                    if w in self._live_dl_workers:
                        self._live_dl_workers.remove(w)
                    if self._dl_worker is w:
                        self._dl_worker = None
                    _ORPHANED_DL_WORKERS.append(w)
                    w.finished.connect(lambda worker=w: _cleanup_orphaned_dl_worker(worker))
                    if not w.isRunning():
                        _cleanup_orphaned_dl_worker(w)

    def reject(self) -> None:
        self._stop_dl_workers()
        super().reject()

    def closeEvent(self, event) -> None:
        self._stop_dl_workers()
        super().closeEvent(event)

    def _set_length(self, mins: int, secs: int) -> None:
        self.min_spin.setValue(mins)
        self.sec_spin.setValue(secs)

    def _pick_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose Output Folder for Generated WAVs", self.dir_edit.text())
        if d:
            self.dir_edit.setText(d)

    def _pick_model_dir(self) -> None:
        d = QFileDialog.getExistingDirectory(
            self, "Select YuE2-3B-ONNX Model Folder", self.model_dir_edit.text()
        )
        if d:
            self.model_dir_edit.setText(d)

    def get_params(self) -> dict:
        engine = str(self.engine_combo.currentData() or "synth")
        min_sec = 15 if engine == "yue2" else 20
        max_sec = 240 if engine == "yue2" else 600
        total_sec = max(min_sec, min(max_sec, self.min_spin.value() * 60 + self.sec_spin.value()))
        return {
            "engine": engine,
            "model_dir": self.model_dir_edit.text().strip(),
            "genre": str(self.genre_combo.currentData() or "Minimal Techno"),
            "custom_style": self.style_edit.text().strip(),
            "instrumental": self.instrumental_chk.isChecked(),
            "lyrics": "" if self.instrumental_chk.isChecked() else self.lyrics_edit.toPlainText().strip(),
            "score_mode": str(self.score_combo.currentData() or "off"),
            "ode_steps": int(self.steps_combo.currentData() or 12),
            "duration_sec": float(total_sec),
            "count": int(self.count_spin.value()),
            "output_dir": self.dir_edit.text().strip() or self._default_dir,
            "auto_load": self.autoload_chk.isChecked(),
            "add_to_queue": self.queue_chk.isChecked(),
        }


def _fmt_dur(sec: float) -> str:
    m = int(sec // 60)
    s = int(sec % 60)
    return f"{m:02d}:{s:02d}"


class _SortableItem(QTableWidgetItem):
    """QTableWidgetItem sorting by numeric/tuple key stored in UserRole + 1."""

    def __lt__(self, other: QTableWidgetItem) -> bool:
        k1 = self.data(Qt.ItemDataRole.UserRole + 1)
        k2 = other.data(Qt.ItemDataRole.UserRole + 1)
        if k1 is not None and k2 is not None:
            try:
                return k1 < k2
            except TypeError:
                pass
        return super().__lt__(other)


class _DraggableTrackTable(QTableWidget):
    """Table supporting dragging WAV rows onto Deck A, Deck B, or the Auto-Mix Queue."""

    def __init__(self, rows: int, cols: int, parent: QWidget | None = None) -> None:
        super().__init__(rows, cols, parent)
        self.setDragEnabled(True)
        self.setDragDropMode(QAbstractItemView.DragDropMode.DragOnly)

    def startDrag(self, supportedActions) -> None:
        urls: List[QUrl] = []
        for idx in self.selectionModel().selectedRows():
            it = self.item(idx.row(), 0)
            if it:
                p = it.data(Qt.ItemDataRole.UserRole)
                if p:
                    urls.append(QUrl.fromLocalFile(p))
        if not urls:
            return
        mime = QMimeData()
        mime.setUrls(urls)
        drag = QDrag(self)
        drag.setMimeData(mime)
        drag.exec(Qt.DropAction.CopyAction)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.rowCount() == 0:
            p = QPainter(self.viewport())
            p.setPen(QColor("#8B9BB4"))
            p.setFont(QFont("Segoe UI", 10))
            p.drawText(
                self.viewport().rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Click 'Open Folder', drag-and-drop WAV/MP3/M4A/FLAC files here, or click 'Generate WAVs…'",
            )


class LibraryPanel(QFrame):
    """Audio Crate & Local Folder Browser."""

    openFolderRequested = pyqtSignal(str)
    defaultMediaPathChanged = pyqtSignal(str)
    addFilesRequested = pyqtSignal(list)
    watchFolderToggled = pyqtSignal(bool)
    refreshLibraryRequested = pyqtSignal()
    generateDemoRequested = pyqtSignal()
    loadDeckRequested = pyqtSignal(str, str)  # (deck_id, path)
    addToQueueRequested = pyqtSignal(str)     # (path)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BottomCard")
        self.setAcceptDrops(True)
        self._tracks: List[TrackInfo] = []
        self._deck_a_path: str = ""
        self._deck_b_path: str = ""
        self._default_media_dir: str = ""
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(5)

        bar = QHBoxLayout()
        bar.setSpacing(5)

        title = QLabel("AUDIO LIBRARY & CRATE")
        title.setObjectName("SectionTitle")
        bar.addWidget(title)

        self.progress_lbl = QLabel("")
        self.progress_lbl.setStyleSheet("color: #00D4FF; font-size: 10px; font-weight: 700;")
        bar.addWidget(self.progress_lbl)

        bar.addStretch(1)

        self.folder_btn = QPushButton("Open Folder")
        self.folder_btn.setToolTip("Scan a folder (including subfolders) for WAV/MP3/M4A/FLAC/AIFF/OGG files")
        self.folder_btn.clicked.connect(self._pick_folder)
        bar.addWidget(self.folder_btn)

        self.default_path_btn = QPushButton("Default Path…")
        self.default_path_btn.setToolTip("Set your default media folder for startup library, generated WAVs & recordings")
        self.default_path_btn.clicked.connect(self._pick_default_media_path)
        bar.addWidget(self.default_path_btn)

        self.files_btn = QPushButton("+ Add Tracks")
        self.files_btn.setToolTip("Add WAV, MP3, M4A, AAC, FLAC, OGG, OPUS, AIFF, or WMA files")
        self.files_btn.clicked.connect(self._pick_files)
        bar.addWidget(self.files_btn)

        self.watch_btn = QPushButton("Auto-Watch")
        self.watch_btn.setCheckable(True)
        self.watch_btn.setToolTip("Automatically detect & import newly added audio files in the library folder")
        self.watch_btn.toggled.connect(self.watchFolderToggled.emit)
        bar.addWidget(self.watch_btn)

        self.refresh_btn = QPushButton("↻ Refresh")
        self.refresh_btn.setToolTip("Rescan the active library folder immediately for newly added or removed audio files")
        self.refresh_btn.clicked.connect(self.refreshLibraryRequested.emit)
        bar.addWidget(self.refresh_btn)

        self.demo_btn = QPushButton("Generate WAVs…")
        self.demo_btn.setToolTip("Generate stereo WAV tracks with the YuE2-3B AI Neural Model or Fast Offline Synth")
        self.demo_btn.clicked.connect(self.generateDemoRequested.emit)
        bar.addWidget(self.demo_btn)
        lay.addLayout(bar)

        row2 = QHBoxLayout()
        row2.setSpacing(5)
        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Filter tracks by title, Camelot key (8A), or BPM… (Ctrl+F)")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.textChanged.connect(self._rebuild_table)
        row2.addWidget(self.search_edit, 1)

        self.folder_lbl = QLabel("No folder watched")
        self.folder_lbl.setStyleSheet("color: #8B9BB4; font-size: 11px;")
        row2.addWidget(self.folder_lbl)

        self.load_a_btn = QPushButton("Load → A")
        self.load_a_btn.setStyleSheet("border-color: #00D4FF; color: #00D4FF;")
        self.load_a_btn.clicked.connect(lambda: self._emit_selected_deck("A"))
        row2.addWidget(self.load_a_btn)

        self.load_b_btn = QPushButton("Load → B")
        self.load_b_btn.setStyleSheet("border-color: #FF9500; color: #FF9500;")
        self.load_b_btn.clicked.connect(lambda: self._emit_selected_deck("B"))
        row2.addWidget(self.load_b_btn)

        self.add_q_btn = QPushButton("+ AI Queue")
        self.add_q_btn.setStyleSheet("border-color: #7C4DFF; color: #D1B3FF;")
        self.add_q_btn.clicked.connect(self._emit_selected_queue)
        row2.addWidget(self.add_q_btn)
        lay.addLayout(row2)

        self.table = _DraggableTrackTable(0, 6)
        self.table.setHorizontalHeaderLabels(["Track", "BPM", "Key", "Energy", "Time", "LUFS"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(24)
        self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._show_context_menu)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col, w in [(1, 62), (2, 86), (3, 62), (4, 56), (5, 58)]:
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.Interactive)
            self.table.setColumnWidth(col, w)

        self.table.cellDoubleClicked.connect(self._on_double_click)
        lay.addWidget(self.table, 1)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = url.toLocalFile()
                if p and (os.path.isdir(p) or (os.path.isfile(p) and is_supported_audio(p))):
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event) -> None:
        files: List[str] = []
        for url in event.mimeData().urls():
            p = url.toLocalFile()
            if os.path.isdir(p):
                self.openFolderRequested.emit(p)
            elif os.path.isfile(p) and is_supported_audio(p):
                files.append(p)
        if files:
            self.addFilesRequested.emit(files)
        event.acceptProposedAction()

    def set_default_media_dir(self, folder: str) -> None:
        self._default_media_dir = folder.strip() if folder else ""
        if self._default_media_dir:
            self.default_path_btn.setToolTip(
                f"Default Media Path (saved across sessions): {self._default_media_dir}\n"
                "Used for startup library, file dialogs, generated WAVs & recordings (Click to change)"
            )
            self.default_path_btn.setStyleSheet("border-color: #00D4FF; color: #9CF2FF;")
        else:
            self.default_path_btn.setToolTip(
                "Set your default media folder for startup library, generated WAVs & recordings"
            )
            self.default_path_btn.setStyleSheet("")

    def _pick_default_media_path(self) -> None:
        start_dir = self._default_media_dir or os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(self, "Set Default Media Folder", start_dir)
        if folder:
            self.set_default_media_dir(folder)
            self.defaultMediaPathChanged.emit(folder)

    def _pick_folder(self) -> None:
        start_dir = self._default_media_dir or ""
        folder = QFileDialog.getExistingDirectory(self, "Select Music / Audio Library Folder", start_dir)
        if folder:
            self.openFolderRequested.emit(folder)

    def _pick_files(self) -> None:
        start_dir = self._default_media_dir or ""
        files, _ = QFileDialog.getOpenFileNames(
            self,
            "Add Audio Tracks (WAV / MP3 / M4A / FLAC / AIFF / OGG)",
            start_dir,
            FILE_DIALOG_FILTER,
        )
        if files:
            self.addFilesRequested.emit(files)

    def set_watched_folder_label(self, folder: str) -> None:
        if folder:
            short = folder if len(folder) < 36 else "…" + folder[-33:]
            self.folder_lbl.setText(short)
            self.folder_lbl.setToolTip(folder)
        else:
            self.folder_lbl.setText("No folder watched")
            self.folder_lbl.setToolTip("")

    def set_analysis_progress(self, remaining: int, total: int) -> None:
        if remaining > 0:
            done = max(0, total - remaining)
            self.progress_lbl.setText(f"Analyzing {done}/{total}…")
        else:
            self.progress_lbl.setText(f"{total} tracks" if total > 0 else "")

    def set_loaded_decks(self, path_a: str, path_b: str) -> None:
        na = os.path.normcase(os.path.abspath(path_a)) if path_a else ""
        nb = os.path.normcase(os.path.abspath(path_b)) if path_b else ""
        if na == self._deck_a_path and nb == self._deck_b_path:
            return
        self._deck_a_path = na
        self._deck_b_path = nb
        # Repaint title prefix/colors in place without rebuilding table
        for row in range(self.table.rowCount()):
            it = self.table.item(row, 0)
            if not it:
                continue
            p = it.data(Qt.ItemDataRole.UserRole)
            np_ = os.path.normcase(os.path.abspath(p)) if p else ""
            base_title = it.data(Qt.ItemDataRole.UserRole + 2) or it.text()
            has_err = bool(it.data(Qt.ItemDataRole.UserRole + 3))
            if has_err:
                it.setText(base_title)
                it.setForeground(QColor("#FF6B81"))
            elif np_ and np_ == na and np_ == nb:
                it.setText(f"[A/B] {base_title}")
                it.setForeground(QColor("#00E676"))
            elif np_ == na and np_:
                it.setText(f"[A] {base_title}")
                it.setForeground(QColor("#00D4FF"))
            elif np_ == nb and np_:
                it.setText(f"[B] {base_title}")
                it.setForeground(QColor("#FF9500"))
            else:
                it.setText(base_title)
                it.setForeground(QColor("#E2E8F0"))

    def set_tracks(self, tracks: List[TrackInfo]) -> None:
        self._tracks = list(tracks)
        self._rebuild_table()

    def _populate_row(self, row: int, t: TrackInfo) -> None:
        an = t.analysis
        np_ = os.path.normcase(os.path.abspath(t.path))
        on_a = bool(np_ and np_ == self._deck_a_path)
        on_b = bool(np_ and np_ == self._deck_b_path)
        prefix = "[A/B] " if (on_a and on_b) else ("[A] " if on_a else ("[B] " if on_b else ""))

        it_title = _SortableItem(f"{prefix}{t.title}")
        it_title.setData(Qt.ItemDataRole.UserRole, t.path)
        it_title.setData(Qt.ItemDataRole.UserRole + 1, t.title.lower())
        it_title.setData(Qt.ItemDataRole.UserRole + 2, t.title)
        it_title.setData(Qt.ItemDataRole.UserRole + 3, bool(t.error))
        if on_a and on_b:
            it_title.setForeground(QColor("#00E676"))
        elif on_a:
            it_title.setForeground(QColor("#00D4FF"))
        elif on_b:
            it_title.setForeground(QColor("#FF9500"))
        if t.error:
            it_title.setToolTip(f"Analysis error: {t.error}")
            it_title.setForeground(QColor("#FF6B81"))
        else:
            it_title.setToolTip(t.path)
        self.table.setItem(row, 0, it_title)

        if an is not None:
            cam = parse_camelot(an.camelot) or (99, "Z")
            cols = [
                (f"{an.bpm:.1f}", an.bpm),
                (f"{an.camelot} ({an.key_name})", (cam[0], cam[1])),
                (f"{an.energy:.1f}/10", an.energy),
                (_fmt_dur(an.duration_sec), an.duration_sec),
                (f"{an.lufs:.1f}", an.lufs),
            ]
        elif t.error:
            cols = [("ERR", -1.0), ("—", (99, "Z")), ("—", -1.0), ("—", -1.0), ("—", -99.0)]
        else:
            cols = [("…", 0.0), ("analyzing", (98, "Z")), ("…", 0.0), ("…", 0.0), ("…", -98.0)]

        for c, (val, sort_key) in enumerate(cols, start=1):
            item = _SortableItem(val)
            item.setData(Qt.ItemDataRole.UserRole + 1, sort_key)
            item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            if t.error:
                item.setToolTip(f"Error: {t.error}")
            self.table.setItem(row, c, item)

    def _matches_query(self, t: TrackInfo, query: str) -> bool:
        if not query:
            return True
        an = t.analysis
        bpm_s = f"{an.bpm:.1f} {int(round(an.bpm))}" if an else ""
        meta = f"{t.title} {an.camelot if an else ''} {an.key_name if an else ''} {bpm_s}".lower()
        return query in meta

    def update_single_track(self, t: TrackInfo) -> None:
        """Update one row in place without rebuilding the table or losing scroll position!"""
        norm = os.path.normcase(os.path.abspath(t.path))
        # Find row by matching UserRole path (safe even after column sorting)
        for row in range(self.table.rowCount()):
            it = self.table.item(row, 0)
            if it and os.path.normcase(os.path.abspath(it.data(Qt.ItemDataRole.UserRole) or "")) == norm:
                was_sort = self.table.isSortingEnabled()
                self.table.setSortingEnabled(False)
                self._populate_row(row, t)
                self.table.setSortingEnabled(was_sort)
                return
        # If filtered out before analysis finished, reveal row once its newly detected BPM/Key matches search!
        query = self.search_edit.text().strip().lower()
        if query and self._matches_query(t, query):
            self._rebuild_table()

    def _rebuild_table(self) -> None:
        query = self.search_edit.text().strip().lower()
        filtered = [t for t in self._tracks if self._matches_query(t, query)]

        selected_paths = set(self._selected_paths())
        was_sort = self.table.isSortingEnabled()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(filtered))

        sel_model = self.table.selectionModel()
        model = self.table.model()
        sel_flags = QItemSelectionModel.SelectionFlag.Select | QItemSelectionModel.SelectionFlag.Rows
        for row, t in enumerate(filtered):
            self._populate_row(row, t)
            if t.path in selected_paths and sel_model is not None and model is not None:
                sel_model.select(model.index(row, 0), sel_flags)

        self.table.setSortingEnabled(was_sort)

    def _selected_paths(self) -> List[str]:
        paths: List[str] = []
        for idx in self.table.selectionModel().selectedRows():
            item = self.table.item(idx.row(), 0)
            if item:
                p = item.data(Qt.ItemDataRole.UserRole)
                if p:
                    paths.append(p)
        return paths

    def _emit_selected_deck(self, deck_id: str) -> None:
        paths = self._selected_paths()
        if paths:
            self.loadDeckRequested.emit(deck_id, paths[0])

    def _emit_selected_queue(self) -> None:
        for p in self._selected_paths():
            self.addToQueueRequested.emit(p)

    def _on_double_click(self, row: int, _col: int) -> None:
        item = self.table.item(row, 0)
        if item:
            p = item.data(Qt.ItemDataRole.UserRole)
            if p:
                self.loadDeckRequested.emit("AUTO", p)

    def _path_for_row(self, row: int) -> Optional[str]:
        if row < 0 or row >= self.table.rowCount():
            return None
        it = self.table.item(row, 0)
        if it is None:
            return None
        p = it.data(Qt.ItemDataRole.UserRole)
        return str(p) if p else None

    @staticmethod
    def _build_explorer_select_cmd(file_path: str) -> str:
        """Build a properly quoted Windows Explorer /select command (quotes AFTER comma, never before /select)."""
        target = os.path.normpath(os.path.abspath(file_path))
        return f'explorer.exe /select,"{target}"'

    @staticmethod
    def _reveal_in_file_manager(file_path: str) -> None:
        """Open the exact folder containing `file_path` and highlight the audio file in Explorer."""
        target = os.path.normpath(os.path.abspath(file_path))
        folder = os.path.dirname(target)
        if sys.platform == "win32":
            if os.path.isfile(target):
                # Prefer native Win32 SHOpenFolderAndSelectItems so spaces, commas, brackets,
                # and Unicode in folder/file names NEVER get mangled by explorer.exe argv quoting!
                try:
                    import ctypes
                    from ctypes import wintypes

                    ole32 = ctypes.WinDLL("ole32")
                    shell32 = ctypes.WinDLL("shell32")
                    ole32.CoInitialize.argtypes = [ctypes.c_void_p]
                    ole32.CoInitialize.restype = ctypes.c_long
                    ole32.CoUninitialize.argtypes = []
                    ole32.CoUninitialize.restype = None
                    shell32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
                    shell32.ILCreateFromPathW.restype = ctypes.c_void_p
                    shell32.SHOpenFolderAndSelectItems.argtypes = [
                        ctypes.c_void_p,
                        wintypes.UINT,
                        ctypes.c_void_p,
                        wintypes.DWORD,
                    ]
                    shell32.SHOpenFolderAndSelectItems.restype = ctypes.c_long
                    shell32.ILFree.argtypes = [ctypes.c_void_p]
                    shell32.ILFree.restype = None

                    hr_init = ole32.CoInitialize(None)
                    try:
                        pidl = shell32.ILCreateFromPathW(target)
                        if pidl:
                            try:
                                if shell32.SHOpenFolderAndSelectItems(pidl, 0, None, 0) == 0:
                                    return
                            finally:
                                shell32.ILFree(pidl)
                    finally:
                        if hr_init in (0, 1):
                            ole32.CoUninitialize()
                except Exception:
                    pass
                # Raw command string (NOT a list!) keeps quotes strictly around the path after "/select,"
                subprocess.Popen(LibraryPanel._build_explorer_select_cmd(target))
                return
            if os.path.isdir(folder):
                os.startfile(folder)  # type: ignore[attr-defined]
                return
        elif sys.platform == "darwin":
            if os.path.isfile(target):
                subprocess.Popen(["open", "-R", target])
            elif os.path.isdir(folder):
                subprocess.Popen(["open", folder])
        elif os.path.isdir(folder):
            QDesktopServices.openUrl(QUrl.fromLocalFile(folder))

    def _show_context_menu(self, pos) -> None:
        # Always target the exact row the user right-clicked (ignore blank space below rows!)
        clicked_row = self.table.rowAt(pos.y())
        clicked_path = self._path_for_row(clicked_row)
        if clicked_row < 0 or not clicked_path:
            return
        if not self.table.selectionModel().isRowSelected(clicked_row):
            self.table.selectRow(clicked_row)

        paths = self._selected_paths()
        if clicked_path not in paths:
            paths = [clicked_path]
        primary = clicked_path

        menu = QMenu(self)
        act_a = menu.addAction("Load → Deck A")
        act_b = menu.addAction("Load → Deck B")
        act_q = menu.addAction("+ Add to AI Queue")
        menu.addSeparator()
        act_dir = menu.addAction("Open Containing Folder")
        chosen = menu.exec(self.table.viewport().mapToGlobal(pos))
        if chosen == act_a:
            self.loadDeckRequested.emit("A", primary)
        elif chosen == act_b:
            self.loadDeckRequested.emit("B", primary)
        elif chosen == act_q:
            for p in paths:
                self.addToQueueRequested.emit(p)
        elif chosen == act_dir:
            self._reveal_in_file_manager(primary)
