"""Built-in Hardware DJ Controller MIDI Presets:
- Pioneer DJ / AlphaTheta (DDJ-FLX10, DDJ-1000, DDJ-FLX4, DDJ-400, DDJ-SX/SR)
- Numark (Mixtrack Pro FX, Platinum FX, NS4FX)
- Denon DJ (MC4000, MC7000, Prime MIDI Mode)
- Native Instruments Traktor Kontrol (S2/S4/Z1 MIDI Mode)
- Generic / Custom MIDI Learn
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple


@dataclass
class MidiBinding:
    action: str               # e.g. "deck_a.play", "mixer.crossfader"
    msg_type: str             # "note" | "cc" | "cc14" | "jog"
    channel: int              # 1 .. 16
    number: int               # MIDI note or CC (MSB for cc14)
    lsb_number: Optional[int] = None  # LSB CC for 14-bit Pioneer faders
    invert: bool = False
    jog_mode: str = "offset64"        # "offset64" (Pioneer/Traktor) | "twos_comp" (Numark/Denon)

    def describe(self) -> str:
        t = self.msg_type.upper()
        if self.msg_type == "cc14" and self.lsb_number is not None:
            return f"Ch {self.channel} · {t} {self.number}/{self.lsb_number}"
        return f"Ch {self.channel} · {t} {self.number}"

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "MidiBinding":
        return cls(
            action=str(d["action"]),
            msg_type=str(d["msg_type"]),
            channel=int(d["channel"]),
            number=int(d["number"]),
            lsb_number=int(d["lsb_number"]) if d.get("lsb_number") is not None else None,
            invert=bool(d.get("invert", False)),
            jog_mode=str(d.get("jog_mode", "offset64")),
        )


# Canonical list of mappable DJ actions: (action_id, human_label, kind)
# kind: "button" | "continuous" | "jog"
DJ_ACTIONS: List[Tuple[str, str, str]] = [
    # Deck A
    ("deck_a.play", "Deck A — Play / Pause", "button"),
    ("deck_a.cue", "Deck A — CUE (Hold Audition)", "button"),
    ("deck_a.back_to_start", "Deck A — Back to Start (0:00)", "button"),
    ("deck_a.sync", "Deck A — Beat Sync", "button"),
    ("deck_a.pitch", "Deck A — Tempo / Pitch Fader", "continuous"),
    ("deck_a.jog", "Deck A — Jog Wheel (Nudge / Scrub)", "jog"),
    ("deck_a.loop_toggle", "Deck A — Loop Active Toggle", "button"),
    ("deck_a.loop_half", "Deck A — Loop ÷2", "button"),
    ("deck_a.loop_double", "Deck A — Loop ×2", "button"),
    ("deck_a.beatjump_back", "Deck A — Beatjump −4 Beats", "button"),
    ("deck_a.beatjump_fwd", "Deck A — Beatjump +4 Beats", "button"),
    ("deck_a.hot_cue_1", "Deck A — Hot Cue 1", "button"),
    ("deck_a.hot_cue_2", "Deck A — Hot Cue 2", "button"),
    ("deck_a.hot_cue_3", "Deck A — Hot Cue 3", "button"),
    ("deck_a.hot_cue_4", "Deck A — Hot Cue 4", "button"),
    ("deck_a.hot_cue_5", "Deck A — Hot Cue 5", "button"),
    ("deck_a.hot_cue_6", "Deck A — Hot Cue 6", "button"),
    ("deck_a.hot_cue_7", "Deck A — Hot Cue 7", "button"),
    ("deck_a.hot_cue_8", "Deck A — Hot Cue 8", "button"),
    # Deck B
    ("deck_b.play", "Deck B — Play / Pause", "button"),
    ("deck_b.cue", "Deck B — CUE (Hold Audition)", "button"),
    ("deck_b.back_to_start", "Deck B — Back to Start (0:00)", "button"),
    ("deck_b.sync", "Deck B — Beat Sync", "button"),
    ("deck_b.pitch", "Deck B — Tempo / Pitch Fader", "continuous"),
    ("deck_b.jog", "Deck B — Jog Wheel (Nudge / Scrub)", "jog"),
    ("deck_b.loop_toggle", "Deck B — Loop Active Toggle", "button"),
    ("deck_b.loop_half", "Deck B — Loop ÷2", "button"),
    ("deck_b.loop_double", "Deck B — Loop ×2", "button"),
    ("deck_b.beatjump_back", "Deck B — Beatjump −4 Beats", "button"),
    ("deck_b.beatjump_fwd", "Deck B — Beatjump +4 Beats", "button"),
    ("deck_b.hot_cue_1", "Deck B — Hot Cue 1", "button"),
    ("deck_b.hot_cue_2", "Deck B — Hot Cue 2", "button"),
    ("deck_b.hot_cue_3", "Deck B — Hot Cue 3", "button"),
    ("deck_b.hot_cue_4", "Deck B — Hot Cue 4", "button"),
    ("deck_b.hot_cue_5", "Deck B — Hot Cue 5", "button"),
    ("deck_b.hot_cue_6", "Deck B — Hot Cue 6", "button"),
    ("deck_b.hot_cue_7", "Deck B — Hot Cue 7", "button"),
    ("deck_b.hot_cue_8", "Deck B — Hot Cue 8", "button"),
    # Mixer Channels
    ("deck_a.fader", "CH A — Channel Volume Fader", "continuous"),
    ("deck_a.gain", "CH A — Trim Gain Knob", "continuous"),
    ("deck_a.eq_high", "CH A — High EQ Knob", "continuous"),
    ("deck_a.eq_mid", "CH A — Mid EQ Knob", "continuous"),
    ("deck_a.eq_low", "CH A — Low EQ Knob", "continuous"),
    ("deck_a.kill_low", "CH A — Bass Kill Switch", "button"),
    ("deck_a.filter", "CH A — Color FX / Combo Filter", "continuous"),
    ("deck_a.pfl", "CH A — Headphone Cue (PFL 🎧)", "button"),
    ("deck_b.fader", "CH B — Channel Volume Fader", "continuous"),
    ("deck_b.gain", "CH B — Trim Gain Knob", "continuous"),
    ("deck_b.eq_high", "CH B — High EQ Knob", "continuous"),
    ("deck_b.eq_mid", "CH B — Mid EQ Knob", "continuous"),
    ("deck_b.eq_low", "CH B — Low EQ Knob", "continuous"),
    ("deck_b.kill_low", "CH B — Bass Kill Switch", "button"),
    ("deck_b.filter", "CH B — Color FX / Combo Filter", "continuous"),
    ("deck_b.pfl", "CH B — Headphone Cue (PFL 🎧)", "button"),
    # Master, FX & AI Controls
    ("mixer.crossfader", "Mixer — Crossfader (A ◄─► B)", "continuous"),
    ("mixer.master_vol", "Mixer — Master Volume", "continuous"),
    ("fx1.toggle", "FX1 — On / Off Toggle", "button"),
    ("fx1.dry_wet", "FX1 — Dry / Wet Level", "continuous"),
    ("fx2.toggle", "FX2 — On / Off Toggle", "button"),
    ("fx2.dry_wet", "FX2 — Dry / Wet Level", "continuous"),
    ("ai.toggle_automix", "AI DJ — Toggle Auto-Mix", "button"),
    ("ai.mix_now", "AI DJ — Trigger Mix Now →", "button"),
]

ACTION_KIND_MAP: Dict[str, str] = {aid: kind for aid, _lbl, kind in DJ_ACTIONS}


def _build_pioneer_ddj_preset() -> List[MidiBinding]:
    """Official Pioneer DJ / AlphaTheta DDJ-FLX10, DDJ-1000, DDJ-FLX4, DDJ-400 MIDI map."""
    b: List[MidiBinding] = []
    for ch, deck, pad_ch, flt_cc in [(1, "deck_a", 8, 0x17), (2, "deck_b", 10, 0x18)]:
        b.extend([
            MidiBinding(f"{deck}.play", "note", ch, 0x0B),
            MidiBinding(f"{deck}.cue", "note", ch, 0x0C),
            MidiBinding(f"{deck}.sync", "note", ch, 0x58),
            MidiBinding(f"{deck}.pfl", "note", ch, 0x54),
            MidiBinding(f"{deck}.loop_toggle", "note", ch, 0x14),
            MidiBinding(f"{deck}.loop_half", "note", ch, 0x12),
            MidiBinding(f"{deck}.loop_double", "note", ch, 0x13),
            MidiBinding(f"{deck}.pitch", "cc14", ch, 0x00, 0x20),
            MidiBinding(f"{deck}.jog", "jog", ch, 0x22),
            MidiBinding(f"{deck}.fader", "cc14", ch, 0x13, 0x33),
            MidiBinding(f"{deck}.gain", "cc14", ch, 0x04, 0x24),
            MidiBinding(f"{deck}.eq_high", "cc14", ch, 0x07, 0x27),
            MidiBinding(f"{deck}.eq_mid", "cc14", ch, 0x0B, 0x2B),
            MidiBinding(f"{deck}.eq_low", "cc14", ch, 0x0F, 0x2F),
            MidiBinding(f"{deck}.filter", "cc14", 7, flt_cc, flt_cc + 0x20),
        ])
        for i in range(8):
            b.append(MidiBinding(f"{deck}.hot_cue_{i + 1}", "note", pad_ch, i))

    # Mixer (Ch 7) & Beat FX (Ch 5)
    b.extend([
        MidiBinding("mixer.crossfader", "cc14", 7, 0x1F, 0x3F),
        MidiBinding("mixer.master_vol", "cc14", 7, 0x08, 0x28),
        MidiBinding("fx1.toggle", "note", 5, 0x47),
        MidiBinding("fx1.dry_wet", "cc14", 5, 0x02, 0x22),
    ])
    return b


def _build_numark_mixtrack_preset() -> List[MidiBinding]:
    """Numark Mixtrack Pro FX / Platinum FX / NS4FX MIDI map."""
    b: List[MidiBinding] = []
    for ch, deck, pad_ch in [(1, "deck_a", 5), (2, "deck_b", 6)]:
        b.extend([
            MidiBinding(f"{deck}.play", "note", ch, 0x00),
            MidiBinding(f"{deck}.cue", "note", ch, 0x01),
            MidiBinding(f"{deck}.sync", "note", ch, 0x02),
            MidiBinding(f"{deck}.pfl", "note", ch, 0x1B),
            MidiBinding(f"{deck}.pitch", "cc14", ch, 0x09, 0x29),
            MidiBinding(f"{deck}.jog", "jog", ch, 0x06, jog_mode="twos_comp"),
            MidiBinding(f"{deck}.fader", "cc", ch, 0x1C),
            MidiBinding(f"{deck}.gain", "cc", ch, 0x16),
            MidiBinding(f"{deck}.eq_high", "cc", ch, 0x17),
            MidiBinding(f"{deck}.eq_mid", "cc", ch, 0x18),
            MidiBinding(f"{deck}.eq_low", "cc", ch, 0x19),
            MidiBinding(f"{deck}.filter", "cc", ch, 0x1A),
            MidiBinding(f"{deck}.loop_toggle", "note", pad_ch, 0x40),
        ])
        for i in range(4):
            b.append(MidiBinding(f"{deck}.hot_cue_{i + 1}", "note", pad_ch, 0x14 + i))

    b.extend([
        MidiBinding("mixer.crossfader", "cc", 16, 0x08),
        MidiBinding("fx1.dry_wet", "cc", 9, 0x04),
        MidiBinding("fx1.toggle", "note", 9, 0x00),
        MidiBinding("fx2.toggle", "note", 10, 0x00),
    ])
    return b


def _build_denon_dj_preset() -> List[MidiBinding]:
    """Denon DJ MC4000 / MC7000 / Prime (Controller MIDI Mode) map."""
    b: List[MidiBinding] = []
    for ch, deck in [(1, "deck_a"), (2, "deck_b")]:
        b.extend([
            MidiBinding(f"{deck}.play", "note", ch, 0x00),
            MidiBinding(f"{deck}.cue", "note", ch, 0x01),
            MidiBinding(f"{deck}.sync", "note", ch, 0x02),
            MidiBinding(f"{deck}.pfl", "note", ch, 0x1B),
            MidiBinding(f"{deck}.pitch", "cc14", ch, 0x08, 0x28),
            MidiBinding(f"{deck}.jog", "jog", ch, 0x11, jog_mode="twos_comp"),
            MidiBinding(f"{deck}.fader", "cc", ch, 0x16),
            MidiBinding(f"{deck}.gain", "cc", ch, 0x09),
            MidiBinding(f"{deck}.eq_high", "cc", ch, 0x0B),
            MidiBinding(f"{deck}.eq_mid", "cc", ch, 0x0D),
            MidiBinding(f"{deck}.eq_low", "cc", ch, 0x0F),
            MidiBinding(f"{deck}.filter", "cc", ch, 0x14),
            MidiBinding(f"{deck}.loop_toggle", "note", ch, 0x14),
        ])
        for i in range(4):
            b.append(MidiBinding(f"{deck}.hot_cue_{i + 1}", "note", ch, 0x1C + i))

    b.extend([
        MidiBinding("mixer.crossfader", "cc", 16, 0x08),
        MidiBinding("mixer.master_vol", "cc", 16, 0x07),
    ])
    return b


def _build_traktor_midi_preset() -> List[MidiBinding]:
    """Native Instruments Traktor Kontrol S2 / S4 / Z1 (Standard MIDI Mode via Shift+Mode / Controller Editor)."""
    b: List[MidiBinding] = []
    for ch, deck in [(1, "deck_a"), (2, "deck_b")]:
        b.extend([
            MidiBinding(f"{deck}.play", "note", ch, 0x10),
            MidiBinding(f"{deck}.cue", "note", ch, 0x11),
            MidiBinding(f"{deck}.sync", "note", ch, 0x12),
            MidiBinding(f"{deck}.pfl", "note", ch, 0x13),
            MidiBinding(f"{deck}.loop_toggle", "note", ch, 0x14),
            MidiBinding(f"{deck}.pitch", "cc", ch, 0x01),
            MidiBinding(f"{deck}.jog", "jog", ch, 0x02),
            MidiBinding(f"{deck}.fader", "cc", ch, 0x07),
            MidiBinding(f"{deck}.gain", "cc", ch, 0x08),
            MidiBinding(f"{deck}.eq_high", "cc", ch, 0x09),
            MidiBinding(f"{deck}.eq_mid", "cc", ch, 0x0A),
            MidiBinding(f"{deck}.eq_low", "cc", ch, 0x0B),
            MidiBinding(f"{deck}.filter", "cc", ch, 0x0C),
        ])
        for i in range(4):
            b.append(MidiBinding(f"{deck}.hot_cue_{i + 1}", "note", ch, 0x20 + i))

    b.extend([
        MidiBinding("mixer.crossfader", "cc", 1, 0x0E),
        MidiBinding("mixer.master_vol", "cc", 1, 0x0F),
    ])
    return b


CONTROLLER_PRESETS: Dict[str, Tuple[str, List[MidiBinding]]] = {
    "pioneer_ddj": ("Pioneer DJ — DDJ-FLX10 / DDJ-1000 / DDJ-FLX4 / DDJ-400 / SX", _build_pioneer_ddj_preset()),
    "numark_mixtrack": ("Numark — Mixtrack Pro FX / Platinum FX / NS4FX", _build_numark_mixtrack_preset()),
    "denon_dj": ("Denon DJ — MC4000 / MC7000 / Prime (MIDI Mode)", _build_denon_dj_preset()),
    "traktor_midi": ("NI Traktor Kontrol — S2 / S4 / Z1 (MIDI Mode)", _build_traktor_midi_preset()),
    "custom": ("Generic / Custom Controller (MIDI Learn)", []),
}


def auto_detect_preset(device_name: str) -> str:
    """Guess the best built-in preset from a connected Windows MIDI device name."""
    n = (device_name or "").lower()
    if any(k in n for k in ("ddj", "flx", "pioneer", "xdj", "cdj", "alphatheta", "djm")):
        return "pioneer_ddj"
    if any(k in n for k in ("numark", "mixtrack", "party mix", "ns4", "ns6", "ns7")):
        return "numark_mixtrack"
    if any(k in n for k in ("denon", "mc4000", "mc7000", "prime", "sc5000", "sc6000")):
        return "denon_dj"
    if any(k in n for k in ("traktor", "kontrol", "native instruments")):
        return "traktor_midi"
    return "pioneer_ddj"
