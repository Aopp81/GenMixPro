"""Central Traktor Pro Mixer Panel: Dual FX Rack (dynamic parameter labels/formatters),
Compact 3-Band Kill EQ, Bipolar Filter, Master Clip LED, VU Meters, & Manual Takeover Crossfader."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from ..audio.dsp_filters import BipolarComboFilter
from ..audio.fx_units import ECHO_DIV_LABELS, FX_PARAM_META, FXUnit
from ..audio.mixer_engine import MixerEngine
from ..models import CROSSFADER_CURVES, FX_TYPES
from .theme import COLORS
from .widgets.rotary_knob import RotaryKnob
from .widgets.vu_meter import StereoVUMeter


def _fmt_db(v: float) -> str:
    return f"{v:+.1f}dB"


def _fmt_eq(v: float) -> str:
    if v <= -0.98:
        return "KILL"
    if v < 0.0:
        return f"{int(round((1.0 + v) * 100))}%"
    return f"+{v * 10.0:.1f}dB"


def _fmt_filter(v: float) -> str:
    if abs(v) < 0.015:
        return "OFF"
    hz = BipolarComboFilter.cutoff_hz(v)
    prefix = "LP " if v < 0.0 else "HP "
    return f"{prefix}{hz / 1000.0:.1f}k" if hz >= 1000.0 else f"{prefix}{int(round(hz))}Hz"


def _fmt_pct(v: float) -> str:
    return f"{int(round(v * 100))}%"


def _fmt_fx_p1(fx_type: str, v: float) -> str:
    if fx_type == "Echo Delay":
        idx = min(len(ECHO_DIV_LABELS) - 1, int(v * len(ECHO_DIV_LABELS)))
        return ECHO_DIV_LABELS[idx]
    if fx_type == "Beat Gater":
        rates = ["1/1", "1/2", "1/4", "1/8"]
        return rates[min(3, int(v * 4))]
    if fx_type == "Bitcrusher":
        return f"{int(1 + 23 * (v ** 1.6))}x"
    return f"{int(round(v * 100))}%"


def _fmt_fx_p2(fx_type: str, v: float) -> str:
    if fx_type == "Bitcrusher":
        return f"{16.0 - 13.0 * v:.1f}bit"
    return f"{int(round(v * 100))}%"


class _CrossfaderSlider(QSlider):
    """Horizontal crossfader supporting double-click center reset."""

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(0)
        event.accept()


class _ChannelFaderSlider(QSlider):
    """Vertical channel fader supporting double-click reset to 100%."""

    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(1000)
        event.accept()


class FXStripWidget(QFrame):
    """Compact assignable Traktor FX Unit with dynamic parameter labels and readouts."""

    def __init__(self, fx: FXUnit, accent: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.fx = fx
        self.setObjectName("SubBox")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(5, 4, 5, 4)
        lay.setSpacing(3)

        top = QHBoxLayout()
        top.setSpacing(3)
        self.on_btn = QPushButton(fx.name)
        self.on_btn.setCheckable(True)
        self.on_btn.setFixedWidth(42)
        self.on_btn.setToolTip(f"Enable / Bypass {fx.name} (Echo/Reverb tails ring out smoothly)")
        self.on_btn.clicked.connect(lambda c: setattr(self.fx, "enabled", c))
        top.addWidget(self.on_btn)

        top.addStretch(1)

        self.btn_a = QPushButton("A")
        self.btn_a.setCheckable(True)
        self.btn_a.setChecked(fx.assign_a)
        self.btn_a.setFixedWidth(24)
        self.btn_a.setToolTip(f"Route Deck A through {fx.name}")
        self.btn_a.clicked.connect(lambda c: setattr(self.fx, "assign_a", c))
        top.addWidget(self.btn_a)

        self.btn_b = QPushButton("B")
        self.btn_b.setCheckable(True)
        self.btn_b.setChecked(fx.assign_b)
        self.btn_b.setFixedWidth(24)
        self.btn_b.setToolTip(f"Route Deck B through {fx.name}")
        self.btn_b.clicked.connect(lambda c: setattr(self.fx, "assign_b", c))
        top.addWidget(self.btn_b)
        lay.addLayout(top)

        self.type_combo = QComboBox()
        self.type_combo.addItems(FX_TYPES)
        self.type_combo.setCurrentText(fx.fx_type)
        self.type_combo.setFixedHeight(20)
        self.type_combo.setStyleSheet("font-size: 10px; padding: 1px 5px;")
        self.type_combo.currentTextChanged.connect(self._on_type_changed)
        lay.addWidget(self.type_combo)

        knobs = QHBoxLayout()
        knobs.setSpacing(1)
        p1_lbl, p2_lbl = FX_PARAM_META.get(fx.fx_type, ("P1", "P2"))
        self.knob_dw = RotaryKnob("D/W", 0.0, 1.0, fx.dry_wet, bipolar=False, accent_color=accent, size=32, formatter=_fmt_pct)
        self.knob_p1 = RotaryKnob(
            p1_lbl, 0.0, 1.0, fx.param1, bipolar=False, accent_color=accent, size=32,
            formatter=lambda v: _fmt_fx_p1(self.fx.fx_type, v),
        )
        self.knob_p2 = RotaryKnob(
            p2_lbl, 0.0, 1.0, fx.param2, bipolar=False, accent_color=accent, size=32,
            formatter=lambda v: _fmt_fx_p2(self.fx.fx_type, v),
        )
        self.knob_dw.valueChanged.connect(lambda v: setattr(self.fx, "dry_wet", v))
        self.knob_p1.valueChanged.connect(lambda v: setattr(self.fx, "param1", v))
        self.knob_p2.valueChanged.connect(lambda v: setattr(self.fx, "param2", v))
        knobs.addWidget(self.knob_dw)
        knobs.addWidget(self.knob_p1)
        knobs.addWidget(self.knob_p2)
        lay.addLayout(knobs)

    def _on_type_changed(self, t: str) -> None:
        self.fx.fx_type = t
        p1_lbl, p2_lbl = FX_PARAM_META.get(t, ("P1", "P2"))
        self.knob_p1.set_label(p1_lbl)
        self.knob_p2.set_label(p2_lbl)

    def refresh(self) -> None:
        if self.on_btn.isChecked() != self.fx.enabled:
            self.on_btn.setChecked(self.fx.enabled)
        if self.btn_a.isChecked() != self.fx.assign_a:
            self.btn_a.setChecked(self.fx.assign_a)
        if self.btn_b.isChecked() != self.fx.assign_b:
            self.btn_b.setChecked(self.fx.assign_b)
        if self.type_combo.currentText() != self.fx.fx_type:
            self.type_combo.blockSignals(True)
            self.type_combo.setCurrentText(self.fx.fx_type)
            self.type_combo.blockSignals(False)
            p1_lbl, p2_lbl = FX_PARAM_META.get(self.fx.fx_type, ("P1", "P2"))
            self.knob_p1.set_label(p1_lbl)
            self.knob_p2.set_label(p2_lbl)
        self.knob_dw.set_value_silent(self.fx.dry_wet)
        self.knob_p1.set_value_silent(self.fx.param1)
        self.knob_p2.set_value_silent(self.fx.param2)


class MixerPanel(QFrame):
    """Central 2-Channel DJ Mixer with compact 720p-friendly vertical fit & zero QSS reparses."""

    manualTakeoverRequested = pyqtSignal()

    def __init__(self, mixer: MixerEngine, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.mixer = mixer
        self.setObjectName("MixerPanel")
        self.setMinimumWidth(346)
        self.setMaximumWidth(390)
        self._last_ai_state = ""
        self._last_clip = False
        self._ai_in_transition = False
        self._build_ui()

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(4)

        # 1. Dual FX Units Row
        fx_row = QHBoxLayout()
        fx_row.setSpacing(5)
        self.fx1_strip = FXStripWidget(self.mixer.fx1, COLORS["deck_a"])
        self.fx2_strip = FXStripWidget(self.mixer.fx2, COLORS["deck_b"])
        fx_row.addWidget(self.fx1_strip)
        fx_row.addWidget(self.fx2_strip)
        root.addLayout(fx_row)

        # 2. Central 2-Channel Mixer Strip + Master VU & Pre-Limiter Clip LED
        strips = QHBoxLayout()
        strips.setSpacing(4)

        self.ch_a = self._build_channel_strip("A", COLORS["deck_a"])
        strips.addLayout(self.ch_a["layout"], 1)

        vu_col = QVBoxLayout()
        vu_col.setSpacing(3)
        mst_lbl = QLabel("MST")
        mst_lbl.setObjectName("SectionTitle")
        mst_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        vu_col.addWidget(mst_lbl)

        self.clip_led = QLabel("CLIP")
        self.clip_led.setObjectName("ClipLed")
        self.clip_led.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.clip_led.setToolTip("Pre-limiter master headroom indicator (lights red when driving brickwall limiter)")
        vu_col.addWidget(self.clip_led)

        self.master_vu = StereoVUMeter(width=22, height=130)
        vu_col.addWidget(self.master_vu, 1, Qt.AlignmentFlag.AlignHCenter)

        self.ai_badge = QLabel("MAN")
        self.ai_badge.setObjectName("AIBadge")
        self.ai_badge.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.ai_badge.setToolTip("Mixer control mode: MAN (Manual) / AI (Armed) / MIX (AI Automating)")
        vu_col.addWidget(self.ai_badge)
        strips.addLayout(vu_col)

        self.ch_b = self._build_channel_strip("B", COLORS["deck_b"])
        strips.addLayout(self.ch_b["layout"], 1)

        root.addLayout(strips, 1)

        # 3. Crossfader Section
        xf_box = QFrame()
        xf_box.setObjectName("SubBox")
        xf_lay = QVBoxLayout(xf_box)
        xf_lay.setContentsMargins(7, 4, 7, 4)
        xf_lay.setSpacing(3)

        xf_hdr = QHBoxLayout()
        la = QLabel("A")
        la.setStyleSheet(f"color: {COLORS['deck_a']}; font-weight: 800;")
        xf_hdr.addWidget(la)

        xf_hdr.addStretch(1)
        self.curve_combo = QComboBox()
        for key, label in CROSSFADER_CURVES:
            self.curve_combo.addItem(label, key)
        self.curve_combo.setFixedHeight(20)
        self.curve_combo.setStyleSheet("font-size: 10px; padding: 1px 6px;")
        self.curve_combo.setToolTip("Crossfader mixing law")
        self.curve_combo.currentIndexChanged.connect(self._on_curve_changed)
        xf_hdr.addWidget(self.curve_combo)
        xf_hdr.addStretch(1)

        lb = QLabel("B")
        lb.setStyleSheet(f"color: {COLORS['deck_b']}; font-weight: 800;")
        xf_hdr.addWidget(lb)
        xf_lay.addLayout(xf_hdr)

        self.crossfader = _CrossfaderSlider(Qt.Orientation.Horizontal)
        self.crossfader.setRange(-1000, 1000)
        self.crossfader.setValue(0)
        self.crossfader.setToolTip("Crossfader (Double-click to center · Drag during AI mix for manual takeover)")
        self.crossfader.sliderPressed.connect(self._on_user_xf_grab)
        self.crossfader.valueChanged.connect(self._on_crossfader_changed)
        xf_lay.addWidget(self.crossfader)

        root.addWidget(xf_box)

    def _build_channel_strip(self, deck_id: str, accent: str) -> dict:
        deck = self.mixer.get_deck(deck_id)
        col = QVBoxLayout()
        col.setSpacing(2)

        hdr_row = QHBoxLayout()
        hdr_row.setSpacing(3)
        hdr = QLabel(f"CH {deck_id}")
        hdr.setStyleSheet(f"color: {accent}; font-weight: 800; font-size: 10px;")
        pfl_btn = QPushButton("🎧")
        pfl_btn.setCheckable(True)
        pfl_btn.setFixedSize(24, 17)
        pfl_btn.setStyleSheet("font-size: 10px; padding: 0px;")
        pfl_btn.setToolTip(f"Headphone Cue (PFL) CH {deck_id} — routes pre-fader audio to Ch 3-4 on 4-ch DJ controllers")
        pfl_btn.clicked.connect(lambda c: setattr(deck, "pfl_enabled", c))
        reset_btn = QPushButton("FLAT")
        reset_btn.setFixedHeight(17)
        reset_btn.setStyleSheet("font-size: 8px; padding: 0px 4px;")
        reset_btn.setToolTip(f"Reset CH {deck_id} EQ, Kills, and Filter to unity")
        reset_btn.clicked.connect(lambda: self._reset_channel(deck_id))
        hdr_row.addStretch(1)
        hdr_row.addWidget(hdr)
        hdr_row.addWidget(pfl_btn)
        hdr_row.addWidget(reset_btn)
        hdr_row.addStretch(1)
        col.addLayout(hdr_row)

        gain_knob = RotaryKnob("GAIN", -12.0, 12.0, 0.0, bipolar=True, accent_color="#A3B3C9", size=32, formatter=_fmt_db)
        gain_knob.valueChanged.connect(lambda v: setattr(deck, "gain_db", v))
        col.addWidget(gain_knob, 0, Qt.AlignmentFlag.AlignHCenter)

        def _eq_row(lbl: str, attr: str, kill_attr: str):
            row = QHBoxLayout()
            row.setSpacing(2)
            knob = RotaryKnob(lbl, -1.0, 1.0, 0.0, bipolar=True, accent_color=accent, size=34, formatter=_fmt_eq)
            knob.valueChanged.connect(lambda v: setattr(deck, attr, v))
            kill = QPushButton("K")
            kill.setObjectName("KillBtn")
            kill.setCheckable(True)
            kill.setToolTip(f"Full 24 dB/oct Isolator Kill ({lbl})")
            kill.clicked.connect(lambda c: setattr(deck, kill_attr, c))
            if deck_id == "A":
                row.addWidget(knob)
                row.addWidget(kill, 0, Qt.AlignmentFlag.AlignVCenter)
            else:
                row.addWidget(kill, 0, Qt.AlignmentFlag.AlignVCenter)
                row.addWidget(knob)
            col.addLayout(row)
            return knob, kill

        hi_knob, hi_kill = _eq_row("HI", "eq_high", "kill_high")
        mid_knob, mid_kill = _eq_row("MID", "eq_mid", "kill_mid")
        lo_knob, lo_kill = _eq_row("LOW", "eq_low", "kill_low")

        flt_knob = RotaryKnob("FILTER", -1.0, 1.0, 0.0, bipolar=True, accent_color="#B36BFF", size=36, formatter=_fmt_filter)
        flt_knob.valueChanged.connect(lambda v: setattr(deck, "filter_val", v))
        col.addWidget(flt_knob, 0, Qt.AlignmentFlag.AlignHCenter)

        fader_row = QHBoxLayout()
        fader_row.setSpacing(5)
        fader = _ChannelFaderSlider(Qt.Orientation.Vertical)
        fader.setRange(0, 1000)
        fader.setValue(1000)
        fader.setMinimumHeight(68)
        fader.setToolTip(f"CH {deck_id} Volume Fader (Double-click resets to 100% · Drag during AI mix for manual takeover)")
        fader.sliderPressed.connect(self._on_user_xf_grab)
        fader.valueChanged.connect(lambda v, d=deck: self._on_channel_fader_changed(d, v))

        vu = StereoVUMeter(width=14, height=68)
        fader_row.addStretch(1)
        if deck_id == "A":
            fader_row.addWidget(fader)
            fader_row.addWidget(vu)
        else:
            fader_row.addWidget(vu)
            fader_row.addWidget(fader)
        fader_row.addStretch(1)
        col.addLayout(fader_row, 1)

        return {
            "layout": col,
            "pfl": pfl_btn,
            "gain": gain_knob,
            "hi": hi_knob,
            "mid": mid_knob,
            "lo": lo_knob,
            "kill_hi": hi_kill,
            "kill_mid": mid_kill,
            "kill_lo": lo_kill,
            "filter": flt_knob,
            "fader": fader,
            "vu": vu,
        }

    def _reset_channel(self, deck_id: str) -> None:
        d = self.mixer.get_deck(deck_id)
        d.eq_high = d.eq_mid = d.eq_low = d.filter_val = 0.0
        d.kill_high = d.kill_mid = d.kill_low = False

    def _on_curve_changed(self, idx: int) -> None:
        key = self.curve_combo.itemData(idx)
        if key:
            self.mixer.crossfader_curve = key

    def set_curve_silent(self, curve_key: str) -> None:
        idx = self.curve_combo.findData(curve_key)
        if idx >= 0:
            self.curve_combo.blockSignals(True)
            self.curve_combo.setCurrentIndex(idx)
            self.curve_combo.blockSignals(False)
            self.mixer.crossfader_curve = curve_key

    def _on_user_xf_grab(self) -> None:
        if self._ai_in_transition:
            self.manualTakeoverRequested.emit()

    def _on_channel_fader_changed(self, deck, val: int) -> None:
        self._on_user_xf_grab()
        deck.fader = val / 1000.0

    def _on_crossfader_changed(self, val: int) -> None:
        self._on_user_xf_grab()
        self.mixer.crossfader = val / 1000.0

    def refresh_ui(self, ai_active: bool = False, in_transition: bool = False) -> None:
        self._ai_in_transition = in_transition
        self.fx1_strip.refresh()
        self.fx2_strip.refresh()

        for ch, deck in [(self.ch_a, self.mixer.deck_a), (self.ch_b, self.mixer.deck_b)]:
            if ch["pfl"].isChecked() != deck.pfl_enabled:
                ch["pfl"].setChecked(deck.pfl_enabled)
            ch["gain"].set_value_silent(deck.gain_db)
            ch["hi"].set_value_silent(deck.eq_high)
            ch["mid"].set_value_silent(deck.eq_mid)
            ch["lo"].set_value_silent(deck.eq_low)
            if ch["kill_hi"].isChecked() != deck.kill_high:
                ch["kill_hi"].setChecked(deck.kill_high)
            if ch["kill_mid"].isChecked() != deck.kill_mid:
                ch["kill_mid"].setChecked(deck.kill_mid)
            if ch["kill_lo"].isChecked() != deck.kill_low:
                ch["kill_lo"].setChecked(deck.kill_low)
            ch["filter"].set_value_silent(deck.filter_val)
            if not ch["fader"].isSliderDown():
                fv = int(round(deck.fader * 1000))
                if ch["fader"].value() != fv:
                    ch["fader"].blockSignals(True)
                    ch["fader"].setValue(fv)
                    ch["fader"].blockSignals(False)
            ch["vu"].set_levels(deck.peak_l, deck.peak_r)

        if not self.crossfader.isSliderDown():
            xv = int(round(self.mixer.crossfader * 1000))
            if self.crossfader.value() != xv:
                self.crossfader.blockSignals(True)
                self.crossfader.setValue(xv)
                self.crossfader.blockSignals(False)

        self.master_vu.set_levels(self.mixer.master_peak_l, self.mixer.master_peak_r)

        # Pre-limiter Clip LED (repolish ONLY on transition!)
        clipping = self.mixer.master_clip_hold > 0
        if clipping != self._last_clip:
            self._last_clip = clipping
            self.clip_led.setProperty("clipping", "true" if clipping else "false")
            self.clip_led.style().unpolish(self.clip_led)
            self.clip_led.style().polish(self.clip_led)

        # AI mode badge (repolish ONLY when state changes — zero 30 Hz QSS reparses!)
        ai_state = "mix" if in_transition else ("ai" if ai_active else "man")
        if ai_state != self._last_ai_state:
            self._last_ai_state = ai_state
            self.ai_badge.setText(ai_state.upper())
            self.ai_badge.setProperty("aiState", ai_state)
            self.ai_badge.style().unpolish(self.ai_badge)
            self.ai_badge.style().polish(self.ai_badge)
            self.setProperty("aiActive", ai_state)
            self.style().unpolish(self)
            self.style().polish(self)
