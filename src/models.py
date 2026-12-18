"""Shared data models for MinimalMix Pro."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional
import os
import numpy as np


SAMPLE_RATE = 44100
BLOCK_SIZE = 512

SUPPORTED_AUDIO_EXTS = (
    ".wav",
    ".mp3",
    ".m4a",
    ".aac",
    ".flac",
    ".ogg",
    ".opus",
    ".aiff",
    ".aif",
    ".mp4",
    ".wma",
)

FILE_DIALOG_FILTER = (
    "Audio Files (*.wav *.mp3 *.m4a *.aac *.flac *.ogg *.opus *.aiff *.aif *.mp4 *.wma);;"
    "MP3 / AAC (*.mp3 *.m4a *.aac);;Lossless (*.wav *.flac *.aiff *.aif);;All Files (*.*)"
)

TRANSITION_STYLES = [
    ("smart_auto", "Smart Adaptive (Landscape)"),
    ("bass_swap", "Bass Swap (Club)"),
    ("filter_sweep", "Filter Sweep"),
    ("minimal_blend", "Minimal Long Blend"),
    ("echo_out", "Echo Out"),
    ("drop_cut", "Drop Cut"),
]

FX_TYPES = [
    "Echo Delay",
    "Hall Reverb",
    "Beat Gater",
    "Jet Flanger",
    "Bitcrusher",
]

CROSSFADER_CURVES = [
    ("constant_power", "Constant Power"),
    ("smooth_linear", "Smooth Blend"),
    ("sharp_cut", "Sharp Cut"),
]

CUE_COLORS = [
    "#00D4FF",  # 1: Cyan (Intro)
    "#00E676",  # 2: Green
    "#FFEA00",  # 3: Yellow (Peak/Drop)
    "#FF9100",  # 4: Orange
    "#FF3D57",  # 5: Red (Outro)
    "#D500F9",  # 6: Purple
    "#448AFF",  # 7: Blue
    "#1DE9B6",  # 8: Teal
]


@dataclass
class CuePoint:
    index: int
    time_sec: float
    name: str = ""
    color: str = "#00D4FF"


@dataclass
class TrackSection:
    """Bar-aligned musical phrase/section detected from multi-band frequency analysis."""
    label: str                  # "intro" | "groove" | "breakdown" | "buildup" | "drop" | "outro"
    start_sec: float
    end_sec: float
    low_energy: float = 0.5     # 0..1 normalized sub/kick presence
    mid_energy: float = 0.5     # 0..1 normalized synth/vocal body
    high_energy: float = 0.5    # 0..1 normalized hats/percussion/risers
    vocal_density: float = 0.0  # 0..1 tonal mid-band prominence


@dataclass
class TrackAnalysis:
    bpm: float = 124.0
    beat_times: List[float] = field(default_factory=list)
    downbeat_offset: float = 0.0
    key_name: str = "Am"
    camelot: str = "8A"
    energy: float = 5.0  # 1.0 - 10.0
    lufs: float = -14.0
    auto_gain_db: float = 0.0
    duration_sec: float = 0.0
    mix_in_sec: float = 0.0
    mix_out_sec: float = 0.0
    peak_sec: float = 0.0
    # RGB waveforms: shape (bins, 3) with [low, mid, high] normalized 0..1
    overview_rgb: Optional[np.ndarray] = None
    hires_rgb: Optional[np.ndarray] = None
    hires_hop_sec: float = 0.015  # Exact seconds per scrolling waveform bin
    energy_curve: List[float] = field(default_factory=list)
    # Musical Landscape: bar-aligned frequency bands & detected sections (v3 cache)
    first_drop_sec: float = 0.0
    sections: List[TrackSection] = field(default_factory=list)
    bar_low: List[float] = field(default_factory=list)
    bar_mid: List[float] = field(default_factory=list)
    bar_high: List[float] = field(default_factory=list)
    bar_vocal: List[float] = field(default_factory=list)


@dataclass
class TrackInfo:
    path: str
    title: str = ""
    folder: str = ""
    file_mtime: float = 0.0
    file_size: int = 0
    analysis: Optional[TrackAnalysis] = None
    analyzing: bool = False
    error: str = ""

    def __post_init__(self) -> None:
        if not self.title:
            self.title = os.path.splitext(os.path.basename(self.path))[0]
        if not self.folder:
            self.folder = os.path.dirname(self.path)


@dataclass
class AutoMixItem:
    track_path: str
    title: str = ""
    style: str = "smart_auto"
    bars: int = 16
    fx_type: str = "Echo Delay"
    fx_amount: float = 0.45
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.title:
            self.title = os.path.splitext(os.path.basename(self.track_path))[0]
