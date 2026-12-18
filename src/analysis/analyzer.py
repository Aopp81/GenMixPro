"""Studio DSP Track Analyzer for Minimal Composer WAV files:
- Kick-weighted BPM & circular-mean phase-locked beatgrid
- HPSS + CQT Chroma + EDM/Sha'ath Key & Camelot Wheel detection
- Peak-headroom-capped LUFS Auto-Gain
- Energy-aware Mix-In / Peak / Mix-Out phrase detection
- Exact-hop 3-band RGB Spectrum waveforms with atomic v2 disk cache
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
from typing import List, Optional, Tuple
import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d, uniform_filter1d
from scipy.signal import butter, sosfilt, sosfiltfilt
import librosa
import pyloudnorm as pyln

from ..audio.audio_io import load_audio_stereo
from ..models import SAMPLE_RATE, TrackAnalysis, TrackSection
from ..paths import get_user_data_dir


# Temperley / Sha'ath EDM-tuned key profiles (C=0 .. B=11)
_EDM_MAJOR_PROFILE = np.array(
    [6.6, 2.0, 3.5, 2.3, 4.6, 4.0, 2.5, 5.4, 2.3, 3.7, 2.2, 2.9],
    dtype=np.float64,
)
_EDM_MINOR_PROFILE = np.array(
    [6.5, 2.4, 3.5, 5.4, 2.4, 3.6, 2.3, 5.0, 3.8, 2.5, 3.6, 2.8],
    dtype=np.float64,
)
_NOTE_NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]

KEY_TO_CAMELOT = {
    "C": "8B", "G": "9B", "D": "10B", "A": "11B", "E": "12B", "B": "1B",
    "F#": "2B", "C#": "3B", "Ab": "4B", "Eb": "5B", "Bb": "6B", "F": "7B",
    "Am": "8A", "Em": "9A", "Bm": "10A", "F#m": "11A", "C#m": "12A", "Abm": "1A",
    "Ebm": "2A", "Bbm": "3A", "Fm": "4A", "Cm": "5A", "Gm": "6A", "Dm": "7A",
}


def detect_key_and_camelot(y_mono: np.ndarray, sr: int) -> Tuple[str, str]:
    """Estimate musical key & Camelot code using HPSS harmonic separation + CQT chroma."""
    if len(y_mono) < sr:
        return "Am", "8A"

    # Analyze up to 60s centered around the musical core
    max_len = min(len(y_mono), sr * 60)
    start = max(0, (len(y_mono) - max_len) // 2)
    segment = y_mono[start : start + max_len]

    try:
        # Remove percussive kicks/hi-hats so sub/acid basslines & pads dominate chroma!
        y_harm = librosa.effects.harmonic(segment, margin=2.0)
        chroma = librosa.feature.chroma_cqt(
            y=y_harm,
            sr=sr,
            hop_length=2048,
            fmin=librosa.note_to_hz("C1"),
            n_octaves=6,
        )
    except Exception:
        chroma = librosa.feature.chroma_stft(y=segment, sr=sr, n_fft=4096, hop_length=2048)

    chroma_vec = np.mean(chroma, axis=1)
    if not np.all(np.isfinite(chroma_vec)) or float(np.std(chroma_vec)) < 1e-6:
        return "Am", "8A"

    best_score = -1e9
    best_key = "Am"
    for shift in range(12):
        maj_rot = np.roll(_EDM_MAJOR_PROFILE, shift)
        min_rot = np.roll(_EDM_MINOR_PROFILE, shift)
        maj_corr = float(np.corrcoef(chroma_vec, maj_rot)[0, 1])
        min_corr = float(np.corrcoef(chroma_vec, min_rot)[0, 1])
        if math.isfinite(maj_corr) and maj_corr > best_score:
            best_score = maj_corr
            best_key = _NOTE_NAMES[shift]
        if math.isfinite(min_corr) and min_corr > best_score:
            best_score = min_corr
            best_key = f"{_NOTE_NAMES[shift]}m"

    return best_key, KEY_TO_CAMELOT.get(best_key, "8A")


def compute_rgb_waveform(
    y_mono: np.ndarray,
    sr: int,
    overview_bins: int = 800,
    target_hires_hop_sec: float = 0.015,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compute 3-band RGB waveform envelopes with exact hop timing (zero cumulative drift!)."""
    n = len(y_mono)
    if n < 64:
        return (
            np.zeros((overview_bins, 3), dtype=np.float32),
            np.zeros((64, 3), dtype=np.float32),
            target_hires_hop_sec,
        )

    nyq = sr * 0.5
    low_sos = butter(2, min(0.95, 250.0 / nyq), btype="low", output="sos")
    mid_sos = butter(2, [min(0.9, 250.0 / nyq), min(0.95, 2500.0 / nyq)], btype="band", output="sos")
    high_sos = butter(2, min(0.95, 2500.0 / nyq), btype="high", output="sos")

    low = np.abs(sosfilt(low_sos, y_mono)).astype(np.float32)
    mid = np.abs(sosfilt(mid_sos, y_mono)).astype(np.float32)
    high = np.abs(sosfilt(high_sos, y_mono)).astype(np.float32)

    # Exact integer hop_samples so bin_idx * exact_hop_sec NEVER drifts over 5+ min tracks!
    hop_samples = max(1, int(round(target_hires_hop_sec * sr)))
    exact_hop_sec = hop_samples / float(sr)
    num_hi = max(1, n // hop_samples)
    trim_hi = num_hi * hop_samples

    hi_l = np.max(low[:trim_hi].reshape(num_hi, hop_samples), axis=1)
    hi_m = np.max(mid[:trim_hi].reshape(num_hi, hop_samples), axis=1)
    hi_h = np.max(high[:trim_hi].reshape(num_hi, hop_samples), axis=1)
    hires_rgb = np.stack([hi_l, hi_m, hi_h], axis=1)

    peak_scale = max(float(np.percentile(hires_rgb, 99.2)), 1e-4)
    hires_rgb = np.clip(hires_rgb / peak_scale, 0.0, 1.0).astype(np.float32)

    # Overview waveform via exact fractional bin edges using reduceat
    edges = np.linspace(0, n, overview_bins + 1, dtype=np.int64)[:-1]
    edges = np.minimum(edges, n - 1)
    ov_l = np.maximum.reduceat(low, edges)
    ov_m = np.maximum.reduceat(mid, edges)
    ov_h = np.maximum.reduceat(high, edges)
    overview_rgb = np.stack([ov_l, ov_m, ov_h], axis=1)
    overview_rgb = np.clip(overview_rgb / peak_scale, 0.0, 1.0).astype(np.float32)

    return overview_rgb, hires_rgb, exact_hop_sec


def analyze_musical_landscape(
    y_mono: np.ndarray,
    sr: int,
    bpm: float,
    downbeat_offset: float,
    duration_sec: float,
) -> Tuple[List[TrackSection], float, List[float], List[float], List[float], List[float], Optional[float], Optional[float]]:
    """Pre-read a track's bar-aligned frequency landscape to detect intros, drops, breakdowns, buildups & outros.

    Returns:
        (sections, first_drop_sec, bar_low, bar_mid, bar_high, bar_vocal, best_mix_in, best_mix_out)
    """
    bar_sec = 4.0 * (60.0 / max(60.0, min(200.0, bpm)))
    n_samples = len(y_mono)
    n_bars = int(max(1, math.floor((max(0.1, duration_sec - downbeat_offset)) / bar_sec)))
    if n_samples < sr or n_bars < 2:
        sec = TrackSection("groove", 0.0, round(duration_sec, 3), 0.7, 0.6, 0.5, 0.3)
        return [sec], 0.0, [0.7], [0.6], [0.5], [0.3], None, None

    nyq = sr * 0.5
    # 3 DJ frequency bands: Sub/Kick (20-165 Hz), Vocal/Synth Mid (260-2500 Hz), Hats/Risers (2500-10000 Hz)
    low_sos = butter(2, [min(0.9, 25.0 / nyq), min(0.95, 165.0 / nyq)], btype="band", output="sos")
    mid_sos = butter(2, [min(0.9, 260.0 / nyq), min(0.95, 2500.0 / nyq)], btype="band", output="sos")
    high_sos = butter(2, min(0.95, 2500.0 / nyq), btype="high", output="sos")

    y_low = sosfilt(low_sos, y_mono).astype(np.float32)
    y_mid = sosfilt(mid_sos, y_mono).astype(np.float32)
    y_high = sosfilt(high_sos, y_mono).astype(np.float32)

    # True in-band spectral flatness (260-2500 Hz ONLY) distinguishes tonal vocals/leads/pads from noisy percussion
    try:
        stft_mag = np.abs(librosa.stft(y_mono, n_fft=1024, hop_length=512))
        freqs = librosa.fft_frequencies(sr=sr, n_fft=1024)
        mid_mask = (freqs >= 260.0) & (freqs <= 2500.0)
        s_mid = stft_mag[mid_mask] if np.any(mid_mask) else stft_mag
        s_mid_safe = np.maximum(s_mid, 1e-8)
        geo = np.exp(np.mean(np.log(s_mid_safe), axis=0))
        arith = np.mean(s_mid_safe, axis=0)
        mid_flat = np.clip(geo / np.maximum(arith, 1e-8), 0.0, 1.0).astype(np.float32)
        mid_frame_w = np.maximum(arith - 1e-8, 0.0).astype(np.float32)
        flat_hop_sec = 512.0 / float(sr)
    except Exception:
        mid_flat = np.full(max(1, n_bars), 0.55, dtype=np.float32)
        mid_frame_w = np.ones(max(1, n_bars), dtype=np.float32)
        flat_hop_sec = bar_sec

    raw_low = np.zeros(n_bars, dtype=np.float64)
    raw_mid = np.zeros(n_bars, dtype=np.float64)
    raw_high = np.zeros(n_bars, dtype=np.float64)
    bar_tonality = np.zeros(n_bars, dtype=np.float64)

    for b in range(n_bars):
        t0 = max(0.0, downbeat_offset + b * bar_sec)
        t1 = min(duration_sec, downbeat_offset + (b + 1) * bar_sec)
        s0 = max(0, min(n_samples - 1, int(round(t0 * sr))))
        s1 = max(s0 + 1, min(n_samples, int(round(t1 * sr))))

        raw_low[b] = float(np.sqrt(np.mean(y_low[s0:s1] ** 2)))
        raw_mid[b] = float(np.sqrt(np.mean(y_mid[s0:s1] ** 2)))
        raw_high[b] = float(np.sqrt(np.mean(y_high[s0:s1] ** 2)))

        f0 = max(0, min(len(mid_flat) - 1, int(t0 / flat_hop_sec)))
        f1 = max(f0 + 1, min(len(mid_flat), int(t1 / flat_hop_sec)))
        # Energy-weighted in-band flatness so breath pauses/silent frames don't dilute tonal vocal detection!
        fw = mid_frame_w[f0:f1]
        w_sum = float(np.sum(fw))
        avg_flat = float(np.sum(mid_flat[f0:f1] * fw) / w_sum) if w_sum > 1e-6 else 1.0
        bar_tonality[b] = float(np.clip((0.68 - avg_flat) / 0.45, 0.0, 1.0))

    def _norm_bar(arr: np.ndarray) -> np.ndarray:
        ref = max(float(np.percentile(arr, 90)), 1e-5)
        return np.clip(arr / ref, 0.0, 1.0)

    b_low = _norm_bar(raw_low)
    b_mid = _norm_bar(raw_mid)
    b_high = _norm_bar(raw_high)
    # Preserve absolute tonality weighting so noisy percussion never stretches to 1.0 vocal density
    b_vocal = np.clip(b_mid * bar_tonality, 0.0, 1.0)
    b_tot = 0.45 * b_low + 0.35 * b_mid + 0.20 * b_high

    # Body baseline (middle 60% of the track)
    i0 = int(n_bars * 0.20)
    i1 = max(i0 + 1, int(n_bars * 0.80))
    body_low = max(float(np.median(b_low[i0:i1])), 0.25)
    body_tot = max(float(np.median(b_tot[i0:i1])), 0.25)

    # 1. Detect First Drop (first sustained kick/sub entry in the opening 48% of the track)
    first_drop_bar = 0
    search_end = max(2, int(n_bars * 0.48))
    for b in range(search_end):
        if b_low[b] >= body_low * 0.72:
            if b + 1 >= n_bars or b_low[b + 1] >= body_low * 0.60:
                first_drop_bar = b
                break
    # Snap first_drop_bar gently to nearby 4-bar phrase boundary when within 1 bar
    if first_drop_bar >= 3 and (first_drop_bar % 4) in (1, 3):
        snapped = int(round(first_drop_bar / 4.0) * 4)
        if 0 < snapped < n_bars and b_low[snapped] >= body_low * 0.62:
            first_drop_bar = snapped
    first_drop_sec = round(max(0.0, downbeat_offset + first_drop_bar * bar_sec), 3)

    # 2. Detect Outro start in final 32% (where kick/sub or total energy steps down cleanly)
    outro_bar = n_bars
    if n_bars >= 16:
        tail_lo = int(n_bars * 0.68)
        for b in range(tail_lo, n_bars - 1):
            if b_low[b] < body_low * 0.62 or b_tot[b] < body_tot * 0.72:
                # Confirm it stays reduced toward the end (not a brief 1-bar fill)
                if float(np.mean(b_tot[b:])) < body_tot * 0.82:
                    outro_bar = b
                    break
        if outro_bar == n_bars and n_bars >= 24:
            # Steady-outro club track: treat final 8 bars as outro phrase
            outro_bar = max(first_drop_bar + 8, n_bars - 8)

    # 3. Label each bar: intro | breakdown | buildup | drop | groove | outro
    labels: List[str] = ["groove"] * n_bars
    for b in range(n_bars):
        if b < first_drop_bar:
            labels[b] = "intro"
        elif b >= outro_bar:
            labels[b] = "outro"
        elif b_low[b] < body_low * 0.44 and (b_mid[b] >= 0.14 or b_high[b] >= 0.14):
            labels[b] = "breakdown"
        elif b_low[b] >= body_low * 0.80 and b_tot[b] >= body_tot * 0.82:
            labels[b] = "drop"
        else:
            labels[b] = "groove"

    # Smooth isolated 1-bar blips so sections stay musically coherent
    for b in range(1, n_bars - 1):
        if labels[b - 1] == labels[b + 1] and labels[b] != labels[b - 1]:
            labels[b] = labels[b - 1]

    # Mark Buildups: 2..6 bars of rising energy/highs leading directly into a drop after breakdown/intro
    for b in range(2, n_bars):
        if labels[b] == "drop" and labels[b - 1] in ("breakdown", "groove", "intro"):
            # Look back 2..6 bars for rising energy/highs
            span = 0
            for k in range(1, min(7, b + 1)):
                prev = b - k
                if labels[prev] == "drop":
                    break
                if b_high[prev] >= 0.25 or b_tot[prev] >= body_tot * 0.45:
                    span = k
                else:
                    break
            if span >= 2:
                # Confirm genuine upward buildup slope (stricter for intro->drop so layering club intros stay intro)
                seg_h = b_high[b - span : b]
                seg_t = b_tot[b - span : b]
                is_intro_bu = labels[b - 1] == "intro"
                h_need = 0.14 if is_intro_bu else 0.06
                t_need = 0.16 if is_intro_bu else 0.08
                if (seg_h[-1] >= seg_h[0] + h_need) or (seg_t[-1] >= seg_t[0] + t_need):
                    for k in range(1, min(span, 4) + 1):
                        if labels[b - k] != "outro":
                            labels[b - k] = "buildup"

    # 4. Merge contiguous runs of identical labels into TrackSection spans
    sections: List[TrackSection] = []
    run_start = 0
    for b in range(1, n_bars + 1):
        if b == n_bars or labels[b] != labels[run_start]:
            s_sec = 0.0 if run_start == 0 else round(max(0.0, downbeat_offset + run_start * bar_sec), 3)
            e_sec = round(duration_sec, 3) if b == n_bars else round(min(duration_sec, downbeat_offset + b * bar_sec), 3)
            if e_sec > s_sec:
                sections.append(
                    TrackSection(
                        label=labels[run_start],
                        start_sec=s_sec,
                        end_sec=e_sec,
                        low_energy=round(float(np.mean(b_low[run_start:b])), 3),
                        mid_energy=round(float(np.mean(b_mid[run_start:b])), 3),
                        high_energy=round(float(np.mean(b_high[run_start:b])), 3),
                        vocal_density=round(float(np.mean(b_vocal[run_start:b])), 3),
                    )
                )
            run_start = b

    # 5. Derive smarter phrase-aligned Mix-In & Mix-Out suggestions from the landscape
    best_mix_in: Optional[float] = None
    for b in range(min(n_bars, max(1, first_drop_bar + 1))):
        if b_tot[b] >= 0.18:
            best_mix_in = round(max(0.0, downbeat_offset + b * bar_sec), 3)
            break
    if best_mix_in is not None and first_drop_bar >= 16:
        # Avoid sitting through a >35s ambient intro: start 8-12 bars before first_drop if intro is long
        target_in = max(best_mix_in, first_drop_sec - 12.0 * bar_sec)
        if target_in > best_mix_in and target_in < first_drop_sec - 4.0 * bar_sec:
            best_mix_in = round(target_in, 3)

    best_mix_out: Optional[float] = None
    min_runway = bar_sec * (8.0 if n_bars >= 32 else 3.0)
    max_mix_out = max(duration_sec * 0.55, duration_sec - min_runway)
    if outro_bar < n_bars:
        cand_out = min(max(0.0, downbeat_offset + outro_bar * bar_sec), max_mix_out)
        if duration_sec * 0.55 <= cand_out <= max(0.5, duration_sec - bar_sec * 2.0):
            best_mix_out = round(cand_out, 3)
    if best_mix_out is None:
        # Check for a late breakdown in the final 38% of the track
        for sec in reversed(sections):
            if sec.label == "breakdown" and duration_sec * 0.62 <= sec.start_sec <= max(0.5, duration_sec - bar_sec * 2.0):
                best_mix_out = round(min(sec.start_sec, max_mix_out), 3)
                break

    return (
        sections,
        first_drop_sec,
        [round(float(x), 3) for x in b_low],
        [round(float(x), 3) for x in b_mid],
        [round(float(x), 3) for x in b_high],
        [round(float(x), 3) for x in b_vocal],
        best_mix_in,
        best_mix_out,
    )


def detect_precision_beatgrid(y_22k: np.ndarray, sr: int = 22050) -> Tuple[float, float, List[float]]:
    """Zero-phase kick-attack BPM refinement, 2 ms phase lock, bar-1 downbeat & elastic grid detection.

    - Studio / constant-BPM tracks -> exact sub-0.01 BPM rigid grid locked to actual kick attacks (<3 ms).
    - Drifting / AI-generated (YuE2) / vinyl tracks -> kick-snapped elastic beatgrid tracking tempo drift.
    Returns `(bpm, downbeat_offset, beat_times)` where `beat_times` covers the full track from beat 0
    and `downbeat_offset` marks the first Beat-1 bar downbeat (`beat_times[bar_shift]`).
    """
    duration_sec = len(y_22k) / float(sr)
    if len(y_22k) < max(512, sr) or duration_sec < 1.5:
        bpm_def = 124.0
        bs = 60.0 / bpm_def
        return bpm_def, 0.0, [round(i * bs, 4) for i in range(max(1, int(duration_sec / bs) + 1))]

    nyq = sr * 0.5
    hop = 88  # ~4.0 ms resolution @ 22050 Hz
    dt = hop / float(sr)
    n_frames = max(1, (len(y_22k) - hop) // hop)

    # Zero-phase Butterworth bandpass filters -> ZERO group delay on kick & snare attacks!
    kick_sos = butter(2, [35.0 / nyq, min(0.95, 165.0 / nyq)], btype="band", output="sos")
    mid_sos = butter(2, [min(0.9, 180.0 / nyq), min(0.95, 2800.0 / nyq)], btype="band", output="sos")
    clap_sos = butter(2, [min(0.9, 650.0 / nyq), min(0.95, 4500.0 / nyq)], btype="band", output="sos")

    y_kick = sosfiltfilt(kick_sos, y_22k).astype(np.float32)
    y_mid = sosfiltfilt(mid_sos, y_22k).astype(np.float32)
    y_clap = sosfiltfilt(clap_sos, y_22k).astype(np.float32)

    def _frame_rms(sig: np.ndarray) -> np.ndarray:
        sq = np.empty(len(sig) + 1, dtype=np.float64)
        sq[0] = 0.0
        np.cumsum(sig.astype(np.float64) ** 2, out=sq[1:])
        centers = np.arange(n_frames) * hop
        s0 = np.clip(centers - hop, 0, len(sig))
        s1 = np.clip(centers + hop, 1, len(sig))
        return np.sqrt(np.maximum(0.0, (sq[s1] - sq[s0]) / np.maximum(1, s1 - s0))).astype(np.float32)

    k_rms = _frame_rms(y_kick)
    m_rms = _frame_rms(y_mid)
    c_rms = _frame_rms(y_clap)

    if float(np.max(k_rms)) < 1e-6 and float(np.max(m_rms)) < 1e-6:
        bpm_def = 124.0
        bs = 60.0 / bpm_def
        return bpm_def, 0.0, [round(i * bs, 4) for i in range(max(1, int(duration_sec / bs) + 1))]

    def _onset_flux(rms: np.ndarray) -> np.ndarray:
        lg = np.log1p(rms * 25.0)
        d1 = np.zeros_like(lg)
        d1[1:] = np.maximum(0.0, lg[1:] - lg[:-1])
        d2 = np.zeros_like(lg)
        d2[2:] = np.maximum(0.0, lg[2:] - lg[:-2])
        flux = 0.6 * d1 + 0.4 * d2
        med_r = float(np.percentile(rms, 85)) + 1e-5
        amp_w = np.clip(rms / med_r, 0.0, 1.5)
        flux = flux * (0.35 + 0.65 * amp_w)
        bg_win = max(5, int(round(0.25 / dt)))
        local_bg = uniform_filter1d(flux, size=bg_win, mode="nearest")
        flux = np.maximum(0.0, flux - 0.65 * local_bg)
        p99 = float(np.percentile(flux, 99.5))
        return np.clip(flux / max(p99, 1e-5), 0.0, 2.0).astype(np.float32)

    k_flux = _onset_flux(k_rms)
    m_flux = _onset_flux(m_rms)

    k_peak = float(np.percentile(k_rms, 95))
    m_peak = float(np.percentile(m_rms, 95))
    has_strong_kick = k_peak > 0.15 * max(m_peak, 1e-5)
    drum_flux = (0.72 * k_flux + 0.28 * m_flux) if has_strong_kick else (0.35 * k_flux + 0.65 * m_flux)
    phase_sig = ((0.80 * k_flux + 0.20 * m_flux) if has_strong_kick else (0.40 * k_flux + 0.60 * m_flux)).astype(
        np.float64
    )

    # 1. Coarse tempo candidates from librosa beat_track on zero-phase drum_flux (~12 ms hop)
    ds = 3
    coarse_len = (len(drum_flux) // ds) * ds
    coarse_env = drum_flux[:coarse_len].reshape(-1, ds).max(axis=1) if coarse_len >= ds else drum_flux
    coarse_hop = hop * ds if coarse_len >= ds else hop
    tempo_arr, beat_frames = librosa.beat.beat_track(
        onset_envelope=coarse_env, sr=sr, hop_length=coarse_hop, trim=False
    )
    raw_beats = librosa.frames_to_time(beat_frames, sr=sr, hop_length=coarse_hop)

    cands: List[float] = []
    t0_est = float(np.atleast_1d(tempo_arr)[0])
    if math.isfinite(t0_est) and 20.0 < t0_est < 1000.0:
        cands.append(t0_est)
    if len(raw_beats) >= 8:
        diffs = np.diff(raw_beats)
        med = float(np.median(diffs))
        if med > 1e-3:
            cands.append(60.0 / med)
        valid = diffs[np.abs(diffs - med) < med * 0.12]
        if len(valid) >= 4 and float(np.mean(valid)) > 1e-3:
            cands.append(60.0 / float(np.mean(valid)))

    folded: List[float] = []
    for c in cands:
        b = float(c)
        if not math.isfinite(b) or b <= 10.0 or b > 10000.0:
            continue
        while b < 82.0:
            b *= 2.0
        while b > 166.0:
            b *= 0.5
        folded.append(b)
    if not folded:
        folded = [124.0]

    # 2. Sub-0.01 BPM continuous-frequency phasor refinement on sharp drum attack peaks
    sm_flux = gaussian_filter1d(drum_flux.astype(np.float64), sigma=1.2)
    is_pk = np.zeros(len(sm_flux), dtype=bool)
    if len(sm_flux) >= 3:
        is_pk[1:-1] = (sm_flux[1:-1] > sm_flux[:-2]) & (sm_flux[1:-1] >= sm_flux[2:]) & (sm_flux[1:-1] > 0.12)
    pk_idx = np.where(is_pk)[0]
    if len(pk_idx) > 3000:
        top_sel = np.argpartition(sm_flux[pk_idx], -3000)[-3000:]
        pk_idx = np.sort(pk_idx[top_sel])

    if len(pk_idx) >= 8:
        y_l = sm_flux[pk_idx - 1]
        y_c = sm_flux[pk_idx]
        y_r = sm_flux[pk_idx + 1]
        denom = y_l - 2.0 * y_c + y_r
        delta = np.where(np.abs(denom) > 1e-9, 0.5 * (y_l - y_r) / denom, 0.0)
        delta = np.clip(delta, -0.5, 0.5)
        pk_times = (pk_idx + delta) * dt
        pk_weights = y_c * (0.5 + 0.5 * k_flux[pk_idx]) if has_strong_kick else y_c

        def _phasor_score(bpm_grid: np.ndarray) -> np.ndarray:
            freqs = bpm_grid / 60.0
            ang1 = (2.0 * math.pi) * np.outer(freqs, pk_times)
            z1 = np.abs(np.cos(ang1) @ pk_weights + 1j * (np.sin(ang1) @ pk_weights))
            ang2 = 2.0 * ang1
            z2 = np.abs(np.cos(ang2) @ pk_weights + 1j * (np.sin(ang2) @ pk_weights))
            return z1 + 0.25 * z2

        best_bpm = folded[0]
        best_score = -1.0
        coarse_grids = [np.arange(max(82.0, c - 4.0), min(166.0, c + 4.0) + 1e-6, 0.05) for c in folded]
        grid_a = np.unique(np.round(np.concatenate(coarse_grids), 3))
        scores_a = _phasor_score(grid_a)
        top_k = np.argsort(scores_a)[-5:]
        for idx_c in top_k:
            c_bpm = float(grid_a[idx_c])
            grid_b = np.arange(max(82.0, c_bpm - 0.15), min(166.0, c_bpm + 0.15) + 1e-6, 0.005)
            scores_b = _phasor_score(grid_b)
            bi = int(np.argmax(scores_b))
            if float(scores_b[bi]) > best_score:
                best_score = float(scores_b[bi])
                best_bpm = float(grid_b[bi])

        grid_c = np.arange(max(82.0, best_bpm - 0.015), min(166.0, best_bpm + 0.015) + 1e-6, 0.001)
        scores_c = _phasor_score(grid_c)
        bi_c = int(np.argmax(scores_c))
        best_bpm = float(grid_c[bi_c])
        best_score = float(scores_c[bi_c])

        # Gently snap exact studio 0.5/1.0 BPM masters only when within ±0.018 BPM & >=99.6% score
        nearest_half = round(best_bpm * 2.0) / 2.0
        if abs(best_bpm - nearest_half) <= 0.018 and 82.0 <= nearest_half <= 166.0:
            s_half = float(_phasor_score(np.array([nearest_half]))[0])
            if s_half >= best_score * 0.996:
                best_bpm = nearest_half
    else:
        best_bpm = folded[0]

    bpm = round(float(np.clip(best_bpm, 82.0, 166.0)), 2)
    beat_sec = 60.0 / bpm

    # 3. Exact 2 ms circular kick-attack phase histogram (immune to off-beat hi-hats!)
    n_bins = max(64, int(round(beat_sec / 0.002)))
    frame_times = np.arange(len(phase_sig), dtype=np.float64) * dt
    bin_idx = (np.floor(((frame_times % beat_sec) / beat_sec) * n_bins).astype(np.int64)) % n_bins
    hist = np.bincount(bin_idx, weights=phase_sig, minlength=n_bins)
    hist_sm = gaussian_filter1d(hist, sigma=1.5, mode="wrap")
    pk_bin = int(np.argmax(hist_sm))
    hl, hc, hr = hist_sm[(pk_bin - 1) % n_bins], hist_sm[pk_bin], hist_sm[(pk_bin + 1) % n_bins]
    den = hl - 2.0 * hc + hr
    sub = max(-0.5, min(0.5, 0.5 * (hl - hr) / den)) if abs(den) > 1e-9 else 0.0
    beat_offset = float((((pk_bin + sub) / float(n_bins)) * beat_sec) % beat_sec)

    # 4. Constant-grid verification vs Elastic Kick-Locked Tracking (for YuE2 AI / live drifting tracks!)
    n_const = int(max(1, math.floor((duration_sec - beat_offset) / beat_sec))) + 1
    const_grid = beat_offset + np.arange(n_const, dtype=np.float64) * beat_sec
    sm_kick = gaussian_filter1d(phase_sig, sigma=1.2)
    win_half = max(2, int(round(beat_sec * 0.45 / dt)))
    residuals: List[float] = []
    for bt in const_grid:
        c = int(round(bt / dt))
        i0, i1 = max(0, c - win_half), min(len(sm_kick), c + win_half + 1)
        if i1 <= i0 + 2:
            continue
        seg = sm_kick[i0:i1]
        p_rel = int(np.argmax(seg))
        if seg[p_rel] > 0.22:
            residuals.append(((i0 + p_rel) * dt - bt) * 1000.0)

    const_abs_med = float(np.median(np.abs(residuals))) if len(residuals) >= 6 else 0.0
    drift_ms = 0.0
    if len(residuals) >= 12:
        q = max(4, len(residuals) // 4)
        drift_ms = abs(float(np.median(residuals[-q:])) - float(np.median(residuals[:q])))

    final_grid = const_grid
    if (const_abs_med > 10.0 or drift_ms > 18.0) and len(sm_kick) >= 16:
        # Track drifting tempo with librosa DP on 8 ms zero-phase kick envelope, then snap to 4 ms peaks
        hop_el = hop * 2
        el_len = (len(sm_kick) // 2) * 2
        env_el = sm_kick[:el_len].reshape(-1, 2).max(axis=1).astype(np.float32)
        seed_bpm = float(np.median(folded))
        _t_el, el_frames = librosa.beat.beat_track(
            onset_envelope=env_el,
            sr=sr,
            hop_length=hop_el,
            bpm=seed_bpm,
            tightness=45.0,
            trim=False,
        )
        w_ref = max(2, int(round(0.028 / dt)))
        el_beats: List[float] = []
        for fr in el_frames:
            c4 = int(fr) * 2
            a0, a1 = max(0, c4 - w_ref), min(len(sm_kick), c4 + w_ref + 1)
            if a1 > a0 + 2 and float(np.max(sm_kick[a0:a1])) > 0.18:
                pk4 = a0 + int(np.argmax(sm_kick[a0:a1]))
                if 0 < pk4 < len(sm_kick) - 1:
                    yl, yc, yr = sm_kick[pk4 - 1], sm_kick[pk4], sm_kick[pk4 + 1]
                    dn = yl - 2.0 * yc + yr
                    sb = max(-0.5, min(0.5, 0.5 * (yl - yr) / dn)) if abs(dn) > 1e-9 else 0.0
                    t_b = (pk4 + sb) * dt
                else:
                    t_b = pk4 * dt
            else:
                t_b = c4 * dt
            if not el_beats or t_b > el_beats[-1] + 0.18:
                el_beats.append(float(t_b))

        el_arr = np.asarray(el_beats, dtype=np.float64)
        if len(el_arr) >= 8:
            diffs_el = np.diff(el_arr)
            med_d = float(np.median(diffs_el))
            if med_d > 0.25:
                el_bpm = 60.0 / med_d
                while el_bpm < 82.0:
                    el_bpm *= 2.0
                while el_bpm > 166.0:
                    el_bpm *= 0.5
                el_bpm = round(el_bpm, 2)
                el_bs = 60.0 / el_bpm
            else:
                el_bpm, el_bs = bpm, beat_sec

            el_errs: List[float] = []
            for bt in el_arr:
                c = int(round(bt / dt))
                i0, i1 = max(0, c - win_half), min(len(sm_kick), c + win_half + 1)
                seg = sm_kick[i0:i1]
                if len(seg) > 2 and seg.max() > 0.22:
                    el_errs.append(((i0 + int(np.argmax(seg))) * dt - bt) * 1000.0)
            el_abs_med = float(np.median(np.abs(el_errs))) if el_errs else 999.0

            if el_abs_med < const_abs_med * 0.80:
                # Regularize any extreme breakdown gap/double-hit outside [0.75, 1.25]*el_bs
                cleaned = [float(el_arr[0])]
                for bt in el_arr[1:]:
                    gap = float(bt) - cleaned[-1]
                    if gap < 0.72 * el_bs:
                        continue
                    if gap > 1.38 * el_bs:
                        n_sub = max(2, int(round(gap / el_bs)))
                        for s_i in range(1, n_sub):
                            cleaned.append(cleaned[-1] + gap / n_sub)
                    cleaned.append(float(bt))
                # Extrapolate cleanly to start [0, el_bs) and duration_sec
                head: List[float] = []
                t_h = cleaned[0] - el_bs
                while t_h >= 0.0:
                    head.append(t_h)
                    t_h -= el_bs
                head.reverse()
                tail: List[float] = []
                t_t = cleaned[-1] + el_bs
                while t_t <= duration_sec:
                    tail.append(t_t)
                    t_t += el_bs
                final_grid = np.asarray(head + cleaned + tail, dtype=np.float64)
                bpm = el_bpm
                beat_sec = el_bs
                beat_offset = float(final_grid[0])

    # 5. 4-Beat Bar Downbeat (Beat 1) Phase Detection — keeps ALL beats in `beat_times`,
    #    setting `downbeat_offset = final_grid[bar_shift]` so Beat 1 & Claps (2 & 4) align!
    downbeat_offset = float(final_grid[0]) if len(final_grid) > 0 else 0.0
    if len(final_grid) >= 12:
        n_b = len(final_grid)
        b_kick = np.zeros(n_b, dtype=np.float64)
        b_clap = np.zeros(n_b, dtype=np.float64)
        hw_k = max(1, int(round(0.030 / dt)))
        for idx_b, bt in enumerate(final_grid):
            c = int(round(bt / dt))
            a0, a1 = max(0, c - hw_k), min(len(k_rms), c + hw_k + 1)
            if a1 > a0:
                b_kick[idx_b] = float(np.max(k_rms[a0:a1]))
                b_clap[idx_b] = float(np.max(c_rms[a0:a1]))
        b_kick /= max(float(np.percentile(b_kick, 90)), 1e-5)
        b_clap /= max(float(np.percentile(b_clap, 90)), 1e-5)

        # Bar-level spectral summary novelty: true Beat-1 boundaries maximize bar-to-bar energy change
        bar_nov = np.zeros(4, dtype=np.float64)
        for p in range(4):
            n_full_bars = (n_b - p) // 4
            if n_full_bars >= 3:
                # Average kick + mid energy per 4-beat bar for candidate bar-start phase p
                bar_e = np.zeros((n_full_bars, 2), dtype=np.float64)
                for b_i in range(n_full_bars):
                    i_s = p + b_i * 4
                    bar_e[b_i, 0] = float(np.mean(b_kick[i_s : i_s + 4]))
                    bar_e[b_i, 1] = float(np.mean(b_clap[i_s : i_s + 4]))
                bar_nov[p] = float(np.mean(np.linalg.norm(bar_e[1:] - bar_e[:-1], axis=1)))
        if float(np.max(bar_nov)) > 1e-5:
            bar_nov /= float(np.max(bar_nov))

        phase_scores: List[float] = []
        for p in range(4):
            k13 = float(np.mean(b_kick[p::4])) + float(np.mean(b_kick[(p + 2) % 4 :: 4]))
            k24 = float(np.mean(b_kick[(p + 1) % 4 :: 4])) + float(np.mean(b_kick[(p + 3) % 4 :: 4]))
            c24 = float(np.mean(b_clap[(p + 1) % 4 :: 4])) + float(np.mean(b_clap[(p + 3) % 4 :: 4]))
            c13 = float(np.mean(b_clap[p::4])) + float(np.mean(b_clap[(p + 2) % 4 :: 4]))
            # Prefer Beat 1 having strong kick (1&3), claps on 2&4, and maximal 4-beat bar boundary novelty
            sc = 1.2 * (k13 - k24) + 1.1 * (c24 - c13) + 0.6 * float(bar_nov[p])
            # Gentle tie-break toward p=0 for clean DAW exports starting directly on Bar 1
            if p == 0:
                sc += 0.14
            phase_scores.append(sc)
        bar_shift = int(np.argmax(phase_scores))
        if 0 <= bar_shift < len(final_grid):
            downbeat_offset = float(final_grid[bar_shift])

    beat_times = [round(float(t), 4) for t in final_grid]
    return bpm, round(downbeat_offset, 4), beat_times


class TrackAnalyzer:
    """Analyzes WAV files with atomic persistent disk caching (mtime_ns + normcase)."""

    def __init__(self, cache_dir: Optional[str] = None) -> None:
        if cache_dir is None:
            cache_dir = os.path.join(get_user_data_dir(), ".analysis_cache")
        self.cache_dir = cache_dir
        os.makedirs(self.cache_dir, exist_ok=True)

    def _cache_key(self, path: str) -> str:
        st = os.stat(path)
        norm_p = os.path.normcase(os.path.abspath(path))
        raw = f"{norm_p}|{st.st_size}|{st.st_mtime_ns}|v4"
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _load_cache(self, key: str) -> Optional[TrackAnalysis]:
        meta_p = os.path.join(self.cache_dir, f"{key}.json")
        wf_p = os.path.join(self.cache_dir, f"{key}.npz")
        if not (os.path.exists(meta_p) and os.path.exists(wf_p)):
            return None
        try:
            with open(meta_p, "r", encoding="utf-8") as f:
                meta = json.load(f)
            with np.load(wf_p) as wf:
                ov = wf["overview_rgb"].astype(np.float32).copy()
                hi = wf["hires_rgb"].astype(np.float32).copy()
            sections_raw = meta.get("sections", [])
            sections: List[TrackSection] = []
            for s in sections_raw:
                sections.append(
                    TrackSection(
                        label=str(s["label"]),
                        start_sec=float(s["start_sec"]),
                        end_sec=float(s["end_sec"]),
                        low_energy=float(s.get("low_energy", 0.5)),
                        mid_energy=float(s.get("mid_energy", 0.5)),
                        high_energy=float(s.get("high_energy", 0.5)),
                        vocal_density=float(s.get("vocal_density", 0.0)),
                    )
                )
            an = TrackAnalysis(
                bpm=float(meta["bpm"]),
                beat_times=[float(x) for x in meta["beat_times"]],
                downbeat_offset=float(meta["downbeat_offset"]),
                key_name=str(meta["key_name"]),
                camelot=str(meta["camelot"]),
                energy=float(meta["energy"]),
                lufs=float(meta["lufs"]),
                auto_gain_db=float(meta["auto_gain_db"]),
                duration_sec=float(meta["duration_sec"]),
                mix_in_sec=float(meta["mix_in_sec"]),
                mix_out_sec=float(meta["mix_out_sec"]),
                peak_sec=float(meta["peak_sec"]),
                hires_hop_sec=float(meta.get("hires_hop_sec", 0.015)),
                energy_curve=[float(x) for x in meta.get("energy_curve", [])],
                overview_rgb=ov,
                hires_rgb=hi,
                first_drop_sec=float(meta.get("first_drop_sec", 0.0)),
                sections=sections,
                bar_low=[float(x) for x in meta.get("bar_low", [])],
                bar_mid=[float(x) for x in meta.get("bar_mid", [])],
                bar_high=[float(x) for x in meta.get("bar_high", [])],
                bar_vocal=[float(x) for x in meta.get("bar_vocal", [])],
            )
            if (
                ov.ndim != 2
                or ov.shape[0] <= 0
                or ov.shape[1] != 3
                or hi.ndim != 2
                or hi.shape[0] <= 0
                or hi.shape[1] != 3
                or an.bpm <= 0.0
                or an.duration_sec < 0.0
                or an.hires_hop_sec <= 0.0
                or not all(
                    math.isfinite(v)
                    for v in (
                        an.bpm,
                        an.downbeat_offset,
                        an.energy,
                        an.lufs,
                        an.auto_gain_db,
                        an.duration_sec,
                        an.mix_in_sec,
                        an.mix_out_sec,
                        an.peak_sec,
                        an.hires_hop_sec,
                        an.first_drop_sec,
                    )
                )
                or not (np.all(np.isfinite(ov)) and np.all(np.isfinite(hi)))
                or not all(math.isfinite(x) for x in an.beat_times)
                or (
                    len(an.beat_times) >= 2
                    and any(an.beat_times[i] > an.beat_times[i + 1] for i in range(len(an.beat_times) - 1))
                )
                or not all(math.isfinite(x) for x in an.energy_curve)
                or not all(math.isfinite(x) for x in an.bar_low)
                or not all(math.isfinite(x) for x in an.bar_mid)
                or not all(math.isfinite(x) for x in an.bar_high)
                or not all(math.isfinite(x) for x in an.bar_vocal)
                or not all(
                    math.isfinite(s.start_sec)
                    and math.isfinite(s.end_sec)
                    and math.isfinite(s.low_energy)
                    and math.isfinite(s.mid_energy)
                    and math.isfinite(s.high_energy)
                    and math.isfinite(s.vocal_density)
                    for s in an.sections
                )
            ):
                return None
            return an
        except Exception:
            return None

    def _save_cache(self, key: str, an: TrackAnalysis) -> None:
        meta_p = os.path.join(self.cache_dir, f"{key}.json")
        wf_p = os.path.join(self.cache_dir, f"{key}.npz")
        tmp_wf: Optional[str] = None
        tmp_meta: Optional[str] = None
        try:
            meta = {
                "bpm": an.bpm,
                "beat_times": an.beat_times,
                "downbeat_offset": an.downbeat_offset,
                "key_name": an.key_name,
                "camelot": an.camelot,
                "energy": an.energy,
                "lufs": an.lufs,
                "auto_gain_db": an.auto_gain_db,
                "duration_sec": an.duration_sec,
                "mix_in_sec": an.mix_in_sec,
                "mix_out_sec": an.mix_out_sec,
                "peak_sec": an.peak_sec,
                "hires_hop_sec": an.hires_hop_sec,
                "energy_curve": an.energy_curve,
                "first_drop_sec": an.first_drop_sec,
                "sections": [
                    {
                        "label": s.label,
                        "start_sec": s.start_sec,
                        "end_sec": s.end_sec,
                        "low_energy": s.low_energy,
                        "mid_energy": s.mid_energy,
                        "high_energy": s.high_energy,
                        "vocal_density": s.vocal_density,
                    }
                    for s in an.sections
                ],
                "bar_low": an.bar_low,
                "bar_mid": an.bar_mid,
                "bar_high": an.bar_high,
                "bar_vocal": an.bar_vocal,
            }
            # Commit NPZ first, then JSON as atomic commit marker (prevents orphaned JSON without NPZ)
            fd2, tmp_wf = tempfile.mkstemp(dir=self.cache_dir, suffix=".npz")
            with os.fdopen(fd2, "wb") as f2:
                np.savez_compressed(
                    f2,
                    overview_rgb=an.overview_rgb if an.overview_rgb is not None else np.zeros((10, 3), dtype=np.float32),
                    hires_rgb=an.hires_rgb if an.hires_rgb is not None else np.zeros((10, 3), dtype=np.float32),
                )
            os.replace(tmp_wf, wf_p)
            tmp_wf = None

            fd, tmp_meta = tempfile.mkstemp(dir=self.cache_dir, suffix=".tmp")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(meta, f, allow_nan=False)
            os.replace(tmp_meta, meta_p)
            tmp_meta = None
        except Exception:
            for leftover in (tmp_wf, tmp_meta):
                if leftover and os.path.exists(leftover):
                    try:
                        os.remove(leftover)
                    except OSError:
                        pass

    def analyze(self, path: str, use_cache: bool = True) -> TrackAnalysis:
        """Run full studio DJ analysis on an audio file (WAV/FLAC/AIFF/OGG)."""
        key = self._cache_key(path)
        if use_cache:
            cached = self._load_cache(key)
            if cached is not None:
                return cached

        sr = SAMPLE_RATE
        stereo = load_audio_stereo(path, target_sr=sr)
        if not np.all(np.isfinite(stereo)):
            stereo = np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0)
        duration_sec = stereo.shape[0] / float(sr)
        y_mono = 0.5 * (stereo[:, 0] + stereo[:, 1])

        # 1. Loudness (LUFS) & Peak-Headroom-Capped Auto-Gain (-14 LUFS target, peak <= -1.0 dBFS!)
        peak_lin = max(float(np.max(np.abs(stereo))), 1e-6)
        peak_db = 20.0 * math.log10(peak_lin)
        try:
            meter = pyln.Meter(sr)
            lufs = float(meter.integrated_loudness(stereo)) if duration_sec >= 0.5 else -14.0
        except Exception:
            rms = float(np.sqrt(np.mean(y_mono ** 2)) + 1e-9)
            lufs = float(20.0 * math.log10(rms))
        if not math.isfinite(lufs) or lufs < -60.0:
            lufs = -14.0

        raw_gain = -14.0 - lufs
        max_safe_gain = -1.0 - peak_db  # Never push solo track peaks above -1.0 dBFS!
        auto_gain_db = float(np.clip(min(raw_gain, max_safe_gain), -9.0, 9.0))

        # 2. Downsample mono to 22050 Hz for librosa beat & key analysis
        analysis_sr = 22050
        y_22k = librosa.resample(y_mono, orig_sr=sr, target_sr=analysis_sr) if sr != analysis_sr else y_mono

        # 3. Zero-Phase Kick-Attack Precision Beatgrid & Elastic Tempo Tracker
        onset_hop = 256
        onset_full = librosa.onset.onset_strength(y=y_22k, sr=analysis_sr, hop_length=onset_hop)
        try:
            bpm, downbeat_offset, beat_times = detect_precision_beatgrid(y_22k, sr=analysis_sr)
        except Exception:
            bpm = 124.0
            beat_sec = 60.0 / bpm
            downbeat_offset = 0.0
            beat_times = [round(i * beat_sec, 4) for i in range(int(duration_sec / beat_sec))]

        # 4. Musical Key & Camelot Code (HPSS + CQT)
        key_name, camelot = detect_key_and_camelot(y_22k, analysis_sr)

        # 5. Energy Rating & Energy-Aware Mix-In / Peak / Mix-Out Phrase Detection
        hop = 2048
        rms_frames = librosa.feature.rms(y=y_22k, frame_length=4096, hop_length=hop)[0]
        bar_sec = (60.0 / max(60.0, bpm)) * 4.0
        if len(rms_frames) > 0:
            rms_max = max(float(np.max(rms_frames)), 1e-5)
            rms_norm = rms_frames / rms_max
            ec_idx = np.linspace(0, len(rms_norm) - 1, 64).astype(np.int64)
            energy_curve = [round(float(x), 3) for x in rms_norm[ec_idx]]

            centroid = float(np.mean(librosa.feature.spectral_centroid(y=y_22k, sr=analysis_sr)))
            onset_mean = float(np.mean(onset_full))
            if not math.isfinite(centroid):
                centroid = 1500.0
            if not math.isfinite(onset_mean):
                onset_mean = 1.0
            raw_energy = (
                0.45 * np.clip((lufs + 26.0) / 18.0, 0.0, 1.0)
                + 0.30 * np.clip(onset_mean / 2.2, 0.0, 1.0)
                + 0.25 * np.clip((centroid - 600.0) / 3400.0, 0.0, 1.0)
            )
            energy = round(float(np.clip(1.0 + raw_energy * 9.0, 1.0, 10.0)), 1)

            times_rms = librosa.frames_to_time(np.arange(len(rms_frames)), sr=analysis_sr, hop_length=hop)
            win = max(1, min(len(rms_norm), int(4.0 * analysis_sr / hop)))
            smooth_rms = np.convolve(rms_norm, np.ones(win) / win, mode="same")
            peak_sec = float(times_rms[int(np.argmax(smooth_rms))])

            # Mix-In: first bar where rhythmic energy crosses 22% of peak
            above = np.where(smooth_rms > 0.22)[0]
            raw_in = float(times_rms[above[0]]) if len(above) > 0 else 0.0
            mix_in_sec = max(0.0, round((raw_in - downbeat_offset) / bar_sec) * bar_sec + downbeat_offset)
            if mix_in_sec > duration_sec * 0.25:
                mix_in_sec = downbeat_offset

            # Mix-Out: detect last significant energy drop in the final 38% of the track!
            tail_start_idx = int(len(smooth_rms) * 0.62)
            tail_end_idx = max(tail_start_idx + 1, int(len(smooth_rms) * 0.94))
            tail_seg = smooth_rms[tail_start_idx:tail_end_idx]
            # Look for sharpest downward energy slope or energy dropping below 65% of body median
            body_med = float(np.median(smooth_rms[int(len(smooth_rms) * 0.2) : tail_start_idx])) if tail_start_idx > 4 else 0.7
            drop_pts = np.where(tail_seg < body_med * 0.78)[0]
            if len(drop_pts) > 0:
                raw_out = float(times_rms[tail_start_idx + int(drop_pts[0])])
            else:
                # Fallback: 16 bars before end on long tracks, 8 bars on short (<90s) tracks
                out_bars = 16.0 if duration_sec >= 120.0 else 8.0
                raw_out = max(duration_sec * 0.55, duration_sec - bar_sec * out_bars)

            mix_out_sec = round((raw_out - downbeat_offset) / bar_sec) * bar_sec + downbeat_offset
            hi_out = max(0.0, min(duration_sec, duration_sec - min(duration_sec * 0.25, max(4.0, bar_sec * 2.0))))
            lo_out = min(hi_out, duration_sec * 0.45)
            mix_out_sec = float(np.clip(mix_out_sec, lo_out, hi_out))
        else:
            energy_curve = [0.5] * 64
            energy = 5.0
            peak_sec = duration_sec * 0.5
            mix_in_sec = 0.0
            mix_out_sec = max(0.0, duration_sec - 8.0)

        # 6. Bar-Aligned Musical Landscape Segmentation (Intro / Groove / Breakdown / Buildup / Drop / Outro)
        (
            sections,
            first_drop_sec,
            bar_low,
            bar_mid,
            bar_high,
            bar_vocal,
            land_mix_in,
            land_mix_out,
        ) = analyze_musical_landscape(y_22k, analysis_sr, bpm, downbeat_offset, duration_sec)
        if land_mix_in is not None:
            mix_in_sec = land_mix_in
        if land_mix_out is not None:
            mix_out_sec = land_mix_out

        # 7. Exact-Hop 3-Band RGB Waveforms
        overview_rgb, hires_rgb, exact_hop_sec = compute_rgb_waveform(
            y_22k, analysis_sr, overview_bins=800, target_hires_hop_sec=0.015
        )

        analysis = TrackAnalysis(
            bpm=bpm,
            beat_times=beat_times,
            downbeat_offset=round(downbeat_offset, 4),
            key_name=key_name,
            camelot=camelot,
            energy=energy,
            lufs=round(lufs, 1),
            auto_gain_db=round(auto_gain_db, 2),
            duration_sec=round(duration_sec, 3),
            mix_in_sec=round(mix_in_sec, 3),
            mix_out_sec=round(mix_out_sec, 3),
            peak_sec=round(peak_sec, 3),
            overview_rgb=overview_rgb,
            hires_rgb=hires_rgb,
            hires_hop_sec=exact_hop_sec,
            energy_curve=energy_curve,
            first_drop_sec=first_drop_sec,
            sections=sections,
            bar_low=bar_low,
            bar_mid=bar_mid,
            bar_high=bar_high,
            bar_vocal=bar_vocal,
        )
        if use_cache:
            self._save_cache(key, analysis)
        return analysis
