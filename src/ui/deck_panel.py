"""Traktor-style Deck Panel: Dirty-checked 30 FPS updates, Hold-to-Audition CUE, Beatjump,
Bar.Beat & Phase indicator, compact responsive 2-row transport/loop layout, and drag-and-drop."""

from __future__ import annotations

import os
from typing import Dict, Optional, Tuple
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPen
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..audio.audio_io import is_supported_audio
from ..audio.mixer_engine import MixerEngine
from .theme import COLORS
from .widgets.waveform_widget import OverviewWaveformWidget, ScrollingWaveformWidget


def _fmt_time(sec: float) -> str:
    sec = max(0.0, sec)
    m = int(sec // 60)
    s = int(sec % 60)
    t = int((sec - int(sec)) * 10)
    return f"{m:02d}:{s:02d}.{t}"


class _ResettableSlider(QSlider):
    """QSlider that resets to default_val on double-click."""

    def __init__(self, orientation: Qt.Orientation, default_val: int = 0, parent: QWidget | None = None) -> None:
        super().__init__(orientation, parent)
        self._default_val = default_val

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(self._default_val)
        event.accept()


class _PhaseBar(QWidget):
    """Compact Traktor-style visual beat phase alignment bar."""

    def __init__(self, accent: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._accent = QColor(accent)
        self._offset = 0.0  # -0.5 .. +0.5
        self._active = False
        self._last_key: Tuple[bool, int] = (False, 0)
        self.setFixedSize(46, 12)
        self.setToolTip("Beat Phase Offset vs opposite deck (centered = phase-locked)")

    def set_offset(self, offset: float, active: bool) -> None:
        q = int(round(max(-0.5, min(0.5, offset)) * 40))
        key = (active, q)
        if key != self._last_key:
            self._last_key = key
            self._offset = offset
            self._active = active
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        w, h = self.width(), self.height()
        p.fillRect(0, 0, w, h, QColor("#0A0C10"))
        p.setPen(QPen(QColor("#232C3D"), 1))
        p.drawRect(0, 0, w - 1, h - 1)
        mid = w // 2
        p.setPen(QPen(QColor("#64748B"), 1))
        p.drawLine(mid, 1, mid, h - 2)
        if self._active:
            bar_x = int(mid + self._offset * (w - 8))
            col = QColor("#00E676") if abs(self._offset) < 0.08 else self._accent
            p.fillRect(min(mid, bar_x), 2, max(2, abs(bar_x - mid)), h - 4, col)


class DeckPanel(QFrame):
    """Full DJ Deck Panel for Deck A or Deck B with zero idle QSS reparsing."""

    fileDropped = pyqtSignal(str, str)  # (deck_id, path)
    hotCuesChanged = pyqtSignal(str)    # (deck_id)

    def __init__(self, deck_id: str, mixer: MixerEngine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.deck_id = deck_id.upper()
        self.mixer = mixer
        self.deck = mixer.get_deck(self.deck_id)
        self.accent = COLORS["deck_a"] if self.deck_id == "A" else COLORS["deck_b"]

        self.setObjectName(f"DeckPanel{self.deck_id}")
        self.setAcceptDrops(True)
        self._updating_ui = False

        # Dirty-checking caches (eliminates 480+ setStyleSheet reparses/sec!)
        self._cue_cache: Dict[int, Optional[Tuple[str, str]]] = {i: None for i in range(8)}
        self._last_play_state: Optional[bool] = None
        self._last_bpm_str: str = ""
        self._last_time_str: str = ""
        self._last_bar_str: str = ""
        self._last_pitch_str: str = ""
        self._last_ag_str: str = ""
        self._full_title: str = "No Track Loaded"

        self._build_ui()

    def _build_ui(self) -> None:
        root = QHBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 6)
        root.setSpacing(6)

        main_col = QVBoxLayout()
        main_col.setSpacing(5)

        # 1. Two-Row Traktor Header
        hdr_row1 = QHBoxLayout()
        hdr_row1.setSpacing(6)

        badge = QLabel(f"DECK {self.deck_id}")
        badge.setObjectName(f"DeckTitle{self.deck_id}")
        hdr_row1.addWidget(badge)

        self.title_lbl = QLabel("No Track Loaded")
        self.title_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.title_lbl.setStyleSheet("font-weight: 700; font-size: 13px; color: #EEF2F7;")
        hdr_row1.addWidget(self.title_lbl, 1)

        self.sync_btn = QPushButton("SYNC")
        self.sync_btn.setCheckable(True)
        self.sync_btn.setFixedWidth(48)
        self.sync_btn.setToolTip("Beat-Sync & phase-lock this deck to Master (Ctrl+S)")
        self.sync_btn.clicked.connect(self._on_sync_clicked)
        hdr_row1.addWidget(self.sync_btn)

        self.master_btn = QPushButton("MST")
        self.master_btn.setCheckable(True)
        self.master_btn.setFixedWidth(44)
        self.master_btn.setToolTip("Set this deck as Master Tempo clock")
        self.master_btn.clicked.connect(self._on_master_clicked)
        hdr_row1.addWidget(self.master_btn)
        main_col.addLayout(hdr_row1)

        hdr_row2 = QHBoxLayout()
        hdr_row2.setSpacing(5)

        self.key_lbl = QLabel("—")
        self.key_lbl.setObjectName("ReadoutMono")
        self.key_lbl.setToolTip("Musical Key & Camelot Wheel Code")
        hdr_row2.addWidget(self.key_lbl)

        self.bpm_lbl = QLabel("124.0 BPM")
        self.bpm_lbl.setObjectName("ReadoutMono")
        self.bpm_lbl.setStyleSheet(
            f"font-family: Consolas, monospace; font-weight: 800; font-size: 12px; "
            f"color: {self.accent}; background-color: #0A0C10; border: 1px solid #232C3D; "
            f"border-radius: 4px; padding: 2px 6px;"
        )
        hdr_row2.addWidget(self.bpm_lbl)

        self.bar_lbl = QLabel("001.1")
        self.bar_lbl.setObjectName("ReadoutMono")
        self.bar_lbl.setToolTip("Current Bar.Beat position")
        hdr_row2.addWidget(self.bar_lbl)

        self.phase_bar = _PhaseBar(self.accent)
        hdr_row2.addWidget(self.phase_bar)

        self.ag_lbl = QLabel("")
        self.ag_lbl.setStyleSheet("color: #8B9BB4; font-family: Consolas, monospace; font-size: 10px;")
        self.ag_lbl.setToolTip("LUFS Auto-Gain compensation applied to this track")
        hdr_row2.addWidget(self.ag_lbl)

        hdr_row2.addStretch(1)

        self.time_lbl = QLabel("00:00.0 / -00:00.0")
        self.time_lbl.setObjectName("ReadoutMono")
        self.time_lbl.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 11px; color: #EEF2F7; "
            "background-color: #0A0C10; border: 1px solid #232C3D; border-radius: 4px; padding: 2px 5px;"
        )
        hdr_row2.addWidget(self.time_lbl)
        main_col.addLayout(hdr_row2)

        # 2. Scrolling High-Res RGB Waveform + Cached Overview Stripe
        self.scroll_wf = ScrollingWaveformWidget(accent_color=self.accent)
        self.scroll_wf.scrubRequested.connect(lambda d: self.deck.nudge_seconds(d, user_initiated=True))
        main_col.addWidget(self.scroll_wf, 2)

        self.overview_wf = OverviewWaveformWidget(accent_color=self.accent)
        self.overview_wf.seekRequested.connect(lambda s: self.deck.seek_seconds(s, user_initiated=True))
        main_col.addWidget(self.overview_wf)

        # 3. Compact Transport + Back-to-Start + Beatjump / Loop Strip
        tr_row = QHBoxLayout()
        tr_row.setSpacing(3)

        self.start_btn = QPushButton("⏮")
        self.start_btn.setFixedWidth(30)
        self.start_btn.setToolTip("Back to Start (00:00.0)")
        self.start_btn.clicked.connect(self._on_back_to_start)
        tr_row.addWidget(self.start_btn)

        self.play_btn = QPushButton("▶ PLAY")
        self.play_btn.setObjectName("PlayBtn")
        self.play_btn.setCheckable(True)
        self.play_btn.setFixedWidth(78)
        shortcut_hint = "Ctrl+1" if self.deck_id == "A" else "Ctrl+2"
        self.play_btn.setToolTip(f"Play / Pause Deck {self.deck_id} ({shortcut_hint})")
        self.play_btn.clicked.connect(self._on_play_clicked)
        tr_row.addWidget(self.play_btn)

        self.cue_btn = QPushButton("CUE")
        self.cue_btn.setObjectName("CueBtn")
        self.cue_btn.setFixedWidth(44)
        self.cue_btn.setToolTip("Hold to audition at cue · Press while playing to return & pause · Press while paused to set cue")
        self.cue_btn.pressed.connect(self.deck.cue_press)
        self.cue_btn.released.connect(self.deck.cue_release)
        tr_row.addWidget(self.cue_btn)

        self.bend_minus = QPushButton("◀ −")
        self.bend_minus.setFixedWidth(34)
        self.bend_minus.setToolTip("While playing: hold to bend tempo slower (−10%) · While paused: nudge back ½ beat")
        self.bend_minus.pressed.connect(lambda: self._on_bend_pressed(-1))
        self.bend_minus.released.connect(lambda: setattr(self.deck, "temp_bend", 0.0))
        tr_row.addWidget(self.bend_minus)

        self.bend_plus = QPushButton("+ ▶")
        self.bend_plus.setFixedWidth(34)
        self.bend_plus.setToolTip("While playing: hold to bend tempo faster (+10%) · While paused: nudge forward ½ beat")
        self.bend_plus.pressed.connect(lambda: self._on_bend_pressed(1))
        self.bend_plus.released.connect(lambda: setattr(self.deck, "temp_bend", 0.0))
        tr_row.addWidget(self.bend_plus)

        self.bj_back = QPushButton("−4b")
        self.bj_back.setFixedWidth(34)
        self.bj_back.setToolTip("Beatjump backward 4 beats (1 bar)")
        self.bj_back.clicked.connect(lambda: self.deck.beatjump(-4.0, user_initiated=True))
        tr_row.addWidget(self.bj_back)

        self.bj_fwd = QPushButton("+4b")
        self.bj_fwd.setFixedWidth(34)
        self.bj_fwd.setToolTip("Beatjump forward 4 beats (1 bar)")
        self.bj_fwd.clicked.connect(lambda: self.deck.beatjump(4.0, user_initiated=True))
        tr_row.addWidget(self.bj_fwd)

        tr_row.addStretch(1)

        # Loop Strip
        self.loop_half_btn = QPushButton("÷2")
        self.loop_half_btn.setFixedWidth(28)
        self.loop_half_btn.setToolTip("Halve loop length")
        self.loop_half_btn.clicked.connect(lambda: self._resize_loop(0.5))
        tr_row.addWidget(self.loop_half_btn)

        self.loop_combo = QComboBox()
        self.loop_combo.addItems(["1/4", "1/2", "1", "2", "4", "8", "16", "32"])
        self.loop_combo.setCurrentText("4")
        self.loop_combo.setFixedWidth(48)
        self.loop_combo.setToolTip("Beat-quantized loop size")
        self.loop_combo.currentTextChanged.connect(self._on_loop_size_changed)
        tr_row.addWidget(self.loop_combo)

        self.loop_active_btn = QPushButton("LOOP")
        self.loop_active_btn.setCheckable(True)
        self.loop_active_btn.setFixedWidth(48)
        self.loop_active_btn.setToolTip("Toggle click-free beat loop")
        self.loop_active_btn.clicked.connect(self._on_loop_toggle)
        tr_row.addWidget(self.loop_active_btn)

        self.loop_dbl_btn = QPushButton("×2")
        self.loop_dbl_btn.setFixedWidth(28)
        self.loop_dbl_btn.setToolTip("Double loop length")
        self.loop_dbl_btn.clicked.connect(lambda: self._resize_loop(2.0))
        tr_row.addWidget(self.loop_dbl_btn)

        main_col.addLayout(tr_row)

        # 4. 8 Hot Cue Pads
        cue_grid = QGridLayout()
        cue_grid.setSpacing(4)
        self.cue_btns: list[QPushButton] = []
        for i in range(8):
            btn = QPushButton(f"{i + 1}")
            btn.setFixedHeight(24)
            btn.setToolTip(f"Hot Cue {i + 1}: Left-click set/jump · Right-click clear")
            btn.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            btn.clicked.connect(lambda _chk, idx=i: self._on_hot_cue_click(idx))
            btn.customContextMenuRequested.connect(lambda _pos, idx=i: self._on_hot_cue_clear(idx))
            cue_grid.addWidget(btn, 0, i)
            self.cue_btns.append(btn)
        main_col.addLayout(cue_grid)

        root.addLayout(main_col, 1)

        # Right-Side Tempo / Pitch Fader Column
        pitch_box = QFrame()
        pitch_box.setObjectName("SubBox")
        pitch_box.setFixedWidth(54)
        pitch_lay = QVBoxLayout(pitch_box)
        pitch_lay.setContentsMargins(3, 5, 3, 5)
        pitch_lay.setSpacing(3)

        p_lbl = QLabel("TEMPO")
        p_lbl.setObjectName("SectionTitle")
        p_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        pitch_lay.addWidget(p_lbl)

        self.pitch_val_lbl = QLabel("+0.0%")
        self.pitch_val_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.pitch_val_lbl.setStyleSheet("font-family: Consolas, monospace; font-size: 10px; color: #CBD5E1;")
        pitch_lay.addWidget(self.pitch_val_lbl)

        self.pitch_slider = _ResettableSlider(Qt.Orientation.Vertical, default_val=0)
        self.pitch_slider.setRange(-160, 160)
        self.pitch_slider.setValue(0)
        self.pitch_slider.setInvertedAppearance(True)
        self.pitch_slider.setToolTip("Tempo / Pitch Fader (Double-click to reset to 0%)")
        self.pitch_slider.valueChanged.connect(self._on_pitch_changed)
        pitch_lay.addWidget(self.pitch_slider, 1, Qt.AlignmentFlag.AlignHCenter)

        self.pitch_reset_btn = QPushButton("0%")
        self.pitch_reset_btn.setFixedHeight(20)
        self.pitch_reset_btn.setStyleSheet("font-size: 10px; padding: 1px;")
        self.pitch_reset_btn.clicked.connect(self._on_pitch_reset)
        pitch_lay.addWidget(self.pitch_reset_btn)

        self.pitch_range_btn = QPushButton("±16%")
        self.pitch_range_btn.setFixedHeight(20)
        self.pitch_range_btn.setStyleSheet("font-size: 10px; padding: 1px;")
        self.pitch_range_btn.setToolTip("Toggle Tempo Fader range (±16% / ±50%)")
        self.pitch_range_btn.clicked.connect(self._on_toggle_pitch_range)
        pitch_lay.addWidget(self.pitch_range_btn)

        root.addWidget(pitch_box)

    # ------------------------------------------------------------------
    # Drag and Drop WAV Support
    # ------------------------------------------------------------------
    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            for url in event.mimeData().urls():
                p = url.toLocalFile()
                if p and os.path.isfile(p) and is_supported_audio(p):
                    event.acceptProposedAction()
                    return

    def dropEvent(self, event) -> None:
        for url in event.mimeData().urls():
            path = url.toLocalFile()
            if path and os.path.isfile(path) and is_supported_audio(path):
                self.fileDropped.emit(self.deck_id, path)
                event.acceptProposedAction()
                break

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._update_elided_title()

    def _update_elided_title(self) -> None:
        fm = self.title_lbl.fontMetrics()
        elided = fm.elidedText(self._full_title, Qt.TextElideMode.ElideRight, max(60, self.title_lbl.width() - 4))
        self.title_lbl.setText(elided)
        self.title_lbl.setToolTip(self._full_title)

    # ------------------------------------------------------------------
    # Control Handlers
    # ------------------------------------------------------------------
    def _on_back_to_start(self) -> None:
        if not self.deck.is_loaded:
            return
        self.deck.seek_seconds(0.0, user_initiated=True)

    def _on_bend_pressed(self, direction: int) -> None:
        if not self.deck.is_loaded:
            return
        if self.deck.playing:
            # Audible ±10% tempo bend while held during playback!
            self.deck.temp_bend = 0.10 * direction
        else:
            # When paused, nudge playhead by ±1/2 beat so the button always works visibly!
            self.deck.beatjump(0.5 * direction, user_initiated=True)

    def _on_play_clicked(self, checked: bool) -> None:
        if not self.deck.is_loaded:
            self.play_btn.setChecked(False)
            return
        if checked:
            self.deck.play()
        else:
            self.deck.pause()

    def _on_sync_clicked(self, checked: bool) -> None:
        if checked:
            self.mixer.sync_deck(self.deck_id, align_phase=True)
        else:
            self.deck.sync_enabled = False
            self.deck.phase_nudge = 0.0

    def _on_master_clicked(self) -> None:
        self.mixer.set_master_deck(self.deck_id)

    def _on_hot_cue_click(self, idx: int) -> None:
        had = idx in self.deck.hot_cues
        self.deck.trigger_hot_cue(idx, auto_play=True, user_initiated=True)
        if not had and idx in self.deck.hot_cues:
            self.hotCuesChanged.emit(self.deck_id)

    def _on_hot_cue_clear(self, idx: int) -> None:
        if idx in self.deck.hot_cues:
            self.deck.clear_hot_cue(idx)
            self.hotCuesChanged.emit(self.deck_id)

    def _parse_loop_beats(self, text: str) -> float:
        if "/" in text:
            a, b = text.split("/")
            return float(a) / float(b)
        return float(text)

    def _on_loop_size_changed(self, text: str) -> None:
        beats = self._parse_loop_beats(text)
        # Preserve existing loop_start when resizing an active loop!
        self.deck.set_loop_length(beats)

    def _on_loop_toggle(self, checked: bool) -> None:
        beats = self._parse_loop_beats(self.loop_combo.currentText())
        self.deck.set_loop(beats=beats, active=checked)

    def _resize_loop(self, factor: float) -> None:
        self.deck.resize_loop(factor)
        b = self.deck.loop_beats
        label = "1/4" if b <= 0.26 else ("1/2" if b <= 0.51 else str(int(round(b))))
        idx = self.loop_combo.findText(label)
        if idx >= 0:
            self.loop_combo.blockSignals(True)
            self.loop_combo.setCurrentIndex(idx)
            self.loop_combo.blockSignals(False)

    def _on_pitch_changed(self, val: int) -> None:
        if self._updating_ui:
            return
        self.deck.pitch_percent = val / 10.0
        self.deck.sync_enabled = False

    def _on_pitch_reset(self) -> None:
        self.deck.pitch_percent = 0.0
        self.deck.sync_enabled = False

    def _set_pitch_range(self, rng: float) -> None:
        self.deck.pitch_range = rng
        lim = int(rng * 10)
        self.pitch_slider.blockSignals(True)
        self.pitch_slider.setRange(-lim, lim)
        self.pitch_slider.blockSignals(False)
        self.pitch_range_btn.setText(f"±{int(rng)}%")

    def _on_toggle_pitch_range(self) -> None:
        new_rng = 50.0 if self.deck.pitch_range < 30.0 else 16.0
        if new_rng < self.deck.pitch_range:
            self.deck.pitch_percent = max(-new_rng, min(new_rng, self.deck.pitch_percent))
            self.deck.sync_enabled = False
        self._set_pitch_range(new_rng)

    def set_loading_state(self, title: str) -> None:
        self._full_title = f"Loading {title}…"
        self._update_elided_title()

    def restore_track_title(self) -> None:
        """Restore the currently loaded track title after a cancelled/failed load without clearing preview waveforms."""
        trk = self.deck.track
        self._full_title = trk.title if trk is not None else "No Track Loaded"
        self._update_elided_title()

    # ------------------------------------------------------------------
    # Refresh from Audio Engine (~30 FPS, 100% dirty-checked!)
    # ------------------------------------------------------------------
    def notify_track_loaded(self, preview_wf=None) -> None:
        trk = self.deck.track
        if trk is None:
            self._full_title = "No Track Loaded"
            self._update_elided_title()
            self.key_lbl.setText("—")
            self.scroll_wf.set_track_data(None, 0.0)
            self.overview_wf.set_track_data(None, 0.0)
            return

        self._full_title = trk.title
        self._update_elided_title()
        has_err = bool(trk.error)
        if trk.analysis:
            self.key_lbl.setText(f"{trk.analysis.camelot} ({trk.analysis.key_name})")
        elif has_err:
            self.key_lbl.setText("—")
        else:
            self.key_lbl.setText("Analyzing…")
        self.scroll_wf.set_track_data(trk.analysis, self.deck.duration_sec, analysis_error=has_err)
        self.overview_wf.set_track_data(trk.analysis, self.deck.duration_sec, analysis_error=has_err)
        if trk.analysis is None and preview_wf is not None:
            self.set_preview_waveform(preview_wf)

    def set_preview_waveform(self, preview_wf) -> None:
        """Show instant RGB waveform preview from already-decoded audio while full analysis finishes."""
        if preview_wf is None or self.deck.track is None or self.deck.track.analysis is not None:
            return
        ov_rgb, hi_rgb, hi_hop = preview_wf
        self.scroll_wf.set_preview_waveform(hi_rgb, hi_hop, self.deck.duration_sec)
        self.overview_wf.set_preview_waveform(ov_rgb, self.deck.duration_sec)

    def refresh_ui(self) -> None:
        d = self.deck
        self._updating_ui = True
        try:
            if d.track and d.track.analysis and self.scroll_wf.analysis is not d.track.analysis:
                self.notify_track_loaded()

            # Play / Sync / Master / Loop (only mutate on change!)
            if d.playing != self._last_play_state:
                self._last_play_state = d.playing
                self.play_btn.setChecked(d.playing)
                self.play_btn.setText("❚❚ PAUSE" if d.playing else "▶ PLAY")

            if self.sync_btn.isChecked() != d.sync_enabled:
                self.sync_btn.setChecked(d.sync_enabled)
            if self.master_btn.isChecked() != d.is_master:
                self.master_btn.setChecked(d.is_master)
            if self.loop_active_btn.isChecked() != d.loop_active:
                self.loop_active_btn.setChecked(d.loop_active)

            # Sync loop length combo if MIDI / external resized loop
            b = d.loop_beats
            lbl_loop = "1/4" if b <= 0.26 else ("1/2" if b <= 0.51 else str(int(round(b))))
            if self.loop_combo.currentText() != lbl_loop:
                idx_l = self.loop_combo.findText(lbl_loop)
                if idx_l >= 0:
                    self.loop_combo.blockSignals(True)
                    self.loop_combo.setCurrentIndex(idx_l)
                    self.loop_combo.blockSignals(False)

            # BPM, Bar.Beat, Auto-Gain & Time (dirty-checked!)
            bpm_s = f"{d.effective_bpm:05.1f} BPM"
            if bpm_s != self._last_bpm_str:
                self._last_bpm_str = bpm_s
                self.bpm_lbl.setText(bpm_s)

            pos = d.position_sec
            rem = max(0.0, d.duration_sec - pos)
            time_s = f"{_fmt_time(pos)} / -{_fmt_time(rem)}"
            if time_s != self._last_time_str:
                self._last_time_str = time_s
                self.time_lbl.setText(time_s)

            if d.is_loaded:
                bar, beat, _ = d.bar_beat_position()
                bar_s = f"{bar:03d}.{beat}"
            else:
                bar_s = "001.1"
            if bar_s != self._last_bar_str:
                self._last_bar_str = bar_s
                self.bar_lbl.setText(bar_s)

            ag_s = f"AG {d.auto_gain_db:+.1f}dB" if (d.is_loaded and abs(d.auto_gain_db) >= 0.1) else ""
            if ag_s != self._last_ag_str:
                self._last_ag_str = ag_s
                self.ag_lbl.setText(ag_s)

            # Visual Phase Offset Bar
            both_loaded = self.mixer.deck_a.is_loaded and self.mixer.deck_b.is_loaded
            off = self.mixer.phase_offset() if self.deck_id == "B" else -self.mixer.phase_offset()
            self.phase_bar.set_offset(off, both_loaded)

            # Pitch slider (auto-expand to ±50% if sync exceeds ±16%)
            if abs(d.pitch_percent) > d.pitch_range + 0.5 and d.pitch_range < 45.0:
                self._set_pitch_range(50.0)
            p_tenths = int(round(d.pitch_percent * 10.0))
            if not self.pitch_slider.isSliderDown():
                clamped = max(self.pitch_slider.minimum(), min(self.pitch_slider.maximum(), p_tenths))
                if self.pitch_slider.value() != clamped:
                    self.pitch_slider.setValue(clamped)
            p_str = f"{d.pitch_percent:+.1f}%"
            if p_str != self._last_pitch_str:
                self._last_pitch_str = p_str
                self.pitch_val_lbl.setText(p_str)

            # Hot Cue Pads — ONLY update style/text when cue state actually changes!
            for i, btn in enumerate(self.cue_btns):
                if i in d.hot_cues:
                    c = d.hot_cues[i]
                    lbl = c.name if c.name and len(c.name) <= 7 else f"{i + 1}"
                    state_key: Optional[Tuple[str, str]] = (lbl, c.color)
                else:
                    state_key = None

                if state_key != self._cue_cache[i]:
                    self._cue_cache[i] = state_key
                    if state_key is not None:
                        lbl, col = state_key
                        btn.setText(lbl)
                        btn.setStyleSheet(
                            f"background-color: #1B2536; color: #FFFFFF; font-size: 10px; font-weight: 700; "
                            f"border: 1px solid {col}; border-bottom: 3px solid {col}; padding: 1px;"
                        )
                    else:
                        btn.setText(f"{i + 1}")
                        btn.setStyleSheet(
                            "background-color: #131822; color: #8B9BB4; font-size: 10px; "
                            "border: 1px solid #222B3B; padding: 1px;"
                        )

            # Dirty-checked Waveforms
            cue_sec = d.cue_point_sample / float(d.fs) if d.is_loaded else 0.0
            self.scroll_wf.update_state(
                pos_sec=pos,
                loop_active=d.loop_active,
                loop_start_sec=d.loop_start / float(d.fs),
                loop_end_sec=d.loop_end / float(d.fs),
                hot_cues=d.hot_cues,
                cue_sec=cue_sec,
            )
            self.overview_wf.update_state(pos_sec=pos, hot_cues=d.hot_cues, cue_sec=cue_sec)
        finally:
            self._updating_ui = False
