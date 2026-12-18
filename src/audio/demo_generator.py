"""Built-in Multi-Genre Electronic WAV Track Generator for MinimalMix Pro.

Synthesizes club-ready, groove-locked stereo 44.1 kHz WAV tracks with customizable
genre, track duration (20s to 10m), and track count, ordered across harmonically
compatible Camelot keys for instant DJ mixing & AI Auto-Mix testing.
"""

from __future__ import annotations

import datetime
import math
import os
from typing import Dict, List, Tuple
import numpy as np
import soundfile as sf

from ..models import SAMPLE_RATE


# Genre configurations:
# (bpm_list, root_midi_list, key_labels, bright, acid_drive, pattern_style, clap_level, arp_level, pad_level)
GENRE_PRESETS: Dict[str, dict] = {
    "Minimal Techno": {
        "bpms": [122.0, 124.0, 126.0, 125.0],
        "roots": [45, 40, 47, 38],  # Am, Em, Bm, Dm (8A, 9A, 10A, 7A)
        "keys": ["Am", "Em", "Bm", "Dm"],
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "bright": 0.48,
        "acid": 0.35,
        "drum_style": "four_on_floor",
        "clap": 0.18,
        "arp": 0.25,
        "pad": 0.50,
        "titles": ["Minimal_Pulse", "Berlin_Groove", "Hypnotic_Line", "Afterhours_Sub"],
    },
    "Deep House": {
        "bpms": [119.0, 121.0, 122.0, 120.0],
        "roots": [45, 40, 43, 38],  # Am, Em, Gm, Dm
        "keys": ["Am", "Em", "Gm", "Dm"],
        "scale": [0, 2, 3, 5, 7, 9, 10],  # Dorian warmth
        "bright": 0.58,
        "acid": 0.15,
        "drum_style": "four_on_floor",
        "clap": 0.38,
        "arp": 0.35,
        "pad": 0.85,
        "titles": ["Velvet_Horizon", "Warm_Rhodes_Cut", "Sunset_Deep", "Midnight_Lounge"],
    },
    "Tech House": {
        "bpms": [125.0, 126.0, 127.0, 126.0],
        "roots": [40, 45, 47, 42],  # Em, Am, Bm, F#m
        "keys": ["Em", "Am", "Bm", "F#m"],
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "bright": 0.68,
        "acid": 0.45,
        "drum_style": "four_on_floor",
        "clap": 0.52,
        "arp": 0.30,
        "pad": 0.35,
        "titles": ["Warehouse_Bounce", "Club_Roller", "Peak_Stomp", "Sub_Shaker"],
    },
    "Acid Techno": {
        "bpms": [132.0, 134.0, 136.0, 134.0],
        "roots": [45, 40, 47, 45],
        "keys": ["Am", "Em", "Bm", "Am"],
        "scale": [0, 1, 3, 5, 7, 8, 10],  # Phrygian acid tension
        "bright": 0.78,
        "acid": 0.92,
        "drum_style": "four_on_floor",
        "clap": 0.35,
        "arp": 0.45,
        "pad": 0.25,
        "titles": ["Acid_303_Tunnel", "Squelch_Drive", "Rave_Voltage", "Dark_Resonance"],
    },
    "Progressive Melodic": {
        "bpms": [122.0, 124.0, 125.0, 123.0],
        "roots": [45, 48, 43, 40],  # Am, C, G, Em
        "keys": ["Am", "Cm", "Gm", "Em"],
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "bright": 0.65,
        "acid": 0.22,
        "drum_style": "four_on_floor",
        "clap": 0.28,
        "arp": 0.85,
        "pad": 0.95,
        "titles": ["Solar_Arp", "Euphoric_Drift", "Skyline_Pulse", "Starlight_Journey"],
    },
    "Melodic Drum & Bass": {
        "bpms": [172.0, 174.0, 172.0, 170.0],
        "roots": [41, 45, 40, 38],  # Fm, Am, Em, Dm
        "keys": ["Fm", "Am", "Em", "Dm"],
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "bright": 0.72,
        "acid": 0.30,
        "drum_style": "dnb_2step",
        "clap": 0.65,
        "arp": 0.65,
        "pad": 0.90,
        "titles": ["Liquid_Rush", "Neon_Breakbeat", "Sub_Velocity", "Cloud_Roller"],
    },
    "Dub Techno": {
        "bpms": [117.0, 118.0, 120.0, 118.0],
        "roots": [45, 38, 43, 40],
        "keys": ["Am", "Dm", "Gm", "Em"],
        "scale": [0, 2, 3, 5, 7, 8, 10],
        "bright": 0.36,
        "acid": 0.18,
        "drum_style": "four_on_floor",
        "clap": 0.12,
        "arp": 0.20,
        "pad": 0.95,
        "titles": ["Basic_Echo", "Tape_Chord_Dub", "Fog_Delay", "Deep_Static"],
    },
    "Ambient / Downtempo": {
        "bpms": [96.0, 100.0, 102.0, 98.0],
        "roots": [45, 48, 43, 40],
        "keys": ["Am", "Cm", "Gm", "Em"],
        "scale": [0, 3, 5, 7, 10, 12],  # Minor pentatonic matching Am/Cm/Gm/Em keys
        "bright": 0.42,
        "acid": 0.08,
        "drum_style": "downtempo",
        "clap": 0.14,
        "arp": 0.55,
        "pad": 1.00,
        "titles": ["Slow_Horizon", "Floating_Chords", "Lunar_Drift", "Quiet_Pulse"],
    },
}


def _midi_to_hz(midi: float) -> float:
    return 440.0 * (2.0 ** ((midi - 69.0) / 12.0))


def _fade_tail(env: np.ndarray, fade_samps: int) -> np.ndarray:
    k = min(len(env), max(4, fade_samps))
    env[-k:] *= 0.5 * (1.0 + np.cos(np.linspace(0.0, math.pi, k)))
    return env


def _synthesize_genre_track(
    bpm: float,
    root_midi: int,
    scale_intervals: List[int],
    duration_sec: float = 48.0,
    bright: float = 0.5,
    acid_drive: float = 0.3,
    drum_style: str = "four_on_floor",
    clap_level: float = 0.25,
    arp_level: float = 0.30,
    pad_level: float = 0.55,
    seed: int = 42,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Fast vectorized synthesizer producing a clean multi-section DJ-mixable stereo track."""
    rng = np.random.default_rng(seed)
    beat_sec = 60.0 / bpm
    bar_sec = beat_sec * 4.0

    # Round requested duration cleanly to nearest 4-bar phrase (minimum 8 bars)
    raw_bars = max(8, int(round(duration_sec / bar_sec)))
    duration_bars = max(8, int(round(raw_bars / 4.0)) * 4)

    total_beats = duration_bars * 4
    total_sec = total_beats * beat_sec
    n_samples = int(total_sec * sr)
    t = np.arange(n_samples, dtype=np.float64) / sr

    left = np.zeros(n_samples, dtype=np.float64)
    right = np.zeros(n_samples, dtype=np.float64)

    # Structural boundaries (intro, main body, mid breakdown, outro)
    intro_bars = max(2, min(8, duration_bars // 6))
    outro_start = max(intro_bars + 4, duration_bars - max(4, min(8, duration_bars // 6)))
    brk_bar = duration_bars // 2

    # 1. Punchy 909-style Kick
    kick_len = int(0.28 * sr)
    kt = np.arange(kick_len, dtype=np.float64) / sr
    kick_freq = (54.0 if drum_style == "dnb_2step" else 47.0) + 135.0 * np.exp(-kt * 28.0)
    kick_phase = 2.0 * math.pi * np.cumsum(kick_freq) / sr
    kick_env = _fade_tail(np.exp(-kt * (11.0 if drum_style == "dnb_2step" else 8.5)) * (1.0 - np.exp(-kt * 600.0)), int(0.008 * sr))
    kick_gain_base = 0.45 if drum_style == "downtempo" else 0.72
    kick_wave = np.tanh(np.sin(kick_phase) * 1.8) * kick_env * kick_gain_base

    step_sec = beat_sec / 4.0
    total_steps = total_beats * 4

    if drum_style == "dnb_2step":
        kick_steps_in_bar = {0, 10}
    elif drum_style == "downtempo":
        kick_steps_in_bar = {0, 6, 10}
    else:
        kick_steps_in_bar = {0, 4, 8, 12}

    for s in range(total_steps):
        if (s % 16) not in kick_steps_in_bar:
            continue
        bar = s // 16
        if bar == brk_bar and (s % 16) >= 8:
            continue
        pos = int(s * step_sec * sr)
        end = min(n_samples, pos + kick_len)
        seg = end - pos
        if seg > 0:
            gain = 0.75 if (bar < intro_bars or bar >= outro_start) else 1.0
            left[pos:end] += kick_wave[:seg] * gain
            right[pos:end] += kick_wave[:seg] * gain

    # 2. Snare / Clap on beats 2 & 4
    if clap_level > 0.02:
        clap_len = int(0.14 * sr)
        ct = np.arange(clap_len, dtype=np.float64) / sr
        c_noise = rng.standard_normal(clap_len)
        c_env = _fade_tail(np.exp(-ct * 22.0) * (1.0 - np.exp(-ct * 500.0)), int(0.006 * sr))
        clap_wave = (c_noise * 0.65 + np.sin(2.0 * math.pi * 190.0 * ct) * 0.35) * c_env * (0.42 * clap_level)
        clap_steps = {4, 12}
        for s in range(total_steps):
            if (s % 16) not in clap_steps:
                continue
            bar = s // 16
            if bar < intro_bars // 2 or bar >= outro_start + 2 or bar == brk_bar:
                continue
            pos = int(s * step_sec * sr)
            end = min(n_samples, pos + clap_len)
            seg = end - pos
            if seg > 0:
                left[pos:end] += clap_wave[:seg] * 0.96
                right[pos:end] += clap_wave[:seg] * 1.04

    # 3. Crisp Hi-Hats
    hh_closed_len = int(0.042 * sr)
    hh_open_len = int(0.15 * sr)
    noise_c = np.diff(rng.standard_normal(hh_closed_len), prepend=0.0)
    hh_closed = _fade_tail(noise_c * np.exp(-np.linspace(0, 7.5, hh_closed_len)), int(0.004 * sr)) * (0.13 + 0.10 * bright)
    noise_o = np.diff(rng.standard_normal(hh_open_len), prepend=0.0)
    hh_open = _fade_tail(noise_o * np.exp(-np.linspace(0, 5.2, hh_open_len)), int(0.006 * sr)) * (0.16 + 0.11 * bright)

    for s in range(total_steps):
        bar = s // 16
        step_in_beat = s % 4
        pos = int(s * step_sec * sr)
        if step_in_beat == 2 and intro_bars // 2 <= bar < outro_start + 2:
            end = min(n_samples, pos + hh_open_len)
            seg = end - pos
            left[pos:end] += hh_open[:seg] * 0.92
            right[pos:end] += hh_open[:seg] * 1.08
        elif step_in_beat in (1, 3):
            end = min(n_samples, pos + hh_closed_len)
            seg = end - pos
            vel = 0.65 if step_in_beat == 1 else 0.90
            left[pos:end] += hh_closed[:seg] * vel * 1.05
            right[pos:end] += hh_closed[:seg] * vel * 0.95

    # 4. Rolling Sub / Acid Bassline (with sweeping resonance harmonics for Acid!)
    bass_pattern = [0, -1, 0, 0, -1, 0, 2, -1, 0, -1, 3, 0, -1, 2, 0, 1]
    note_len = int(step_sec * 0.88 * sr)
    nt = np.arange(note_len, dtype=np.float64) / sr
    bass_env = _fade_tail(np.exp(-nt * (7.2 - 2.0 * acid_drive)) * (1.0 - np.exp(-nt * 300.0)), int(0.008 * sr))

    for s in range(total_steps):
        bar = s // 16
        if bar < intro_bars // 2 or bar >= outro_start + 2:
            continue
        deg = bass_pattern[s % 16]
        if deg < 0:
            continue
        midi = root_midi + scale_intervals[deg % len(scale_intervals)]
        freq = _midi_to_hz(midi)
        # Slow LFO sweeps acid harmonics across bars
        lfo = 0.5 + 0.5 * math.sin(2.0 * math.pi * (bar / 8.0))
        osc = np.sin(2.0 * math.pi * freq * nt) + (0.30 + 0.45 * acid_drive * lfo) * np.sin(4.0 * math.pi * freq * nt)
        if acid_drive > 0.35:
            osc += (0.28 * acid_drive * lfo) * np.sin(6.0 * math.pi * freq * nt)
            osc += (0.18 * acid_drive * (0.4 + 0.6 * lfo)) * np.sin(8.0 * math.pi * freq * nt)
        note = np.tanh(osc * (1.1 + acid_drive * 1.7)) * bass_env * 0.34
        pos = int(s * step_sec * sr)
        end = min(n_samples, pos + note_len)
        seg = end - pos
        if seg > 0:
            left[pos:end] += note[:seg]
            right[pos:end] += note[:seg]

    # 5. Stereo Chord Stabs & Melodic Arpeggio Plucks
    stab_steps = [0, 3, 6, 10, 14] if arp_level < 0.5 else [0, 2, 4, 6, 8, 10, 12, 14]
    stab_len = int(beat_sec * (0.45 if arp_level > 0.5 else 0.65) * sr)
    st_t = np.arange(stab_len, dtype=np.float64) / sr
    stab_env = _fade_tail(np.exp(-st_t * (5.5 - 1.5 * bright)) * (1.0 - np.exp(-st_t * 240.0)), int(0.010 * sr))

    chord_offsets = [12, 12 + scale_intervals[2 % len(scale_intervals)], 12 + scale_intervals[4 % len(scale_intervals)]]
    for s in range(total_steps):
        bar = s // 16
        if bar < intro_bars or bar >= outro_start:
            continue
        if (s % 16) not in stab_steps:
            continue
        shift = 0 if (bar // 4) % 2 == 0 else scale_intervals[3 % len(scale_intervals)]
        sig_l = np.zeros(stab_len, dtype=np.float64)
        sig_r = np.zeros(stab_len, dtype=np.float64)
        if arp_level >= 0.55:
            # Melodic arpeggio note stepping through chord + octave
            note_off = chord_offsets[(s // 2) % len(chord_offsets)] + (12 if ((s // 6) % 2 == 1) else 0)
            f = _midi_to_hz(root_midi + note_off + shift)
            sig_l = np.sin(2.0 * math.pi * f * st_t) + 0.35 * bright * np.sin(4.0 * math.pi * f * st_t)
            sig_r = np.sin(2.0 * math.pi * f * 1.003 * st_t) + 0.35 * bright * np.sin(4.0 * math.pi * f * 0.997 * st_t)
            amp = 0.14 * (0.6 + 0.5 * arp_level)
        else:
            for idx, off in enumerate(chord_offsets):
                f_l = _midi_to_hz(root_midi + off + shift) * (1.0 - 0.002 * idx)
                f_r = _midi_to_hz(root_midi + off + shift) * (1.0 + 0.002 * idx)
                sig_l += np.sin(2.0 * math.pi * f_l * st_t) + 0.30 * bright * np.sin(4.0 * math.pi * f_l * st_t)
                sig_r += np.sin(2.0 * math.pi * f_r * st_t) + 0.30 * bright * np.sin(4.0 * math.pi * f_r * st_t)
            amp = 0.13
        pan = 0.32 if ((s // 3) % 2 == 0) else 0.68
        sig_l *= stab_env * amp * (1.0 - pan * 0.4)
        sig_r *= stab_env * amp * (0.6 + pan * 0.4)
        pos = int(s * step_sec * sr)
        end = min(n_samples, pos + stab_len)
        seg = end - pos
        if seg > 0:
            left[pos:end] += sig_l[:seg]
            right[pos:end] += sig_r[:seg]

    # 6. Atmospheric Wide Stereo Pad
    pad_f1 = _midi_to_hz(root_midi + 12)
    pad_f2 = _midi_to_hz(root_midi + 12 + scale_intervals[4 % len(scale_intervals)])
    pad_lfo = 0.5 + 0.5 * np.sin(2.0 * math.pi * t / (beat_sec * 16.0))
    pad_env = np.clip(t / (beat_sec * 8.0), 0.0, 1.0) * np.clip((total_sec - t) / (beat_sec * 8.0), 0.0, 1.0)
    pad_g = 0.08 * pad_level
    left += (np.sin(2.0 * math.pi * pad_f1 * t) * pad_g + np.sin(2.0 * math.pi * pad_f2 * t * 1.003) * pad_g * 0.72) * pad_lfo * pad_env
    right += (np.sin(2.0 * math.pi * pad_f1 * t * 0.997) * pad_g + np.sin(2.0 * math.pi * pad_f2 * t) * pad_g * 0.72) * (1.0 - 0.3 * pad_lfo) * pad_env

    stereo = np.stack([left, right], axis=1)
    peak = max(float(np.max(np.abs(stereo))), 1e-6)
    stereo = (stereo / peak) * 0.88
    return stereo.astype(np.float32)


def generate_wav_tracks(
    output_dir: str,
    genre: str = "Minimal Techno",
    duration_sec: float = 90.0,
    count: int = 4,
    overwrite: bool = False,
) -> List[str]:
    """Generate `count` harmonically matched stereo WAV tracks for the chosen genre & duration."""
    os.makedirs(output_dir, exist_ok=True)
    preset = GENRE_PRESETS.get(genre, GENRE_PRESETS["Minimal Techno"])
    duration_sec = max(20.0, min(600.0, float(duration_sec)))
    count = max(1, min(8, int(count)))

    genre_slug = "".join(c if c.isalnum() else "_" for c in genre).strip("_")
    dur_tag = f"{int(duration_sec // 60)}m{int(duration_sec % 60):02d}s"
    ts_tag = datetime.datetime.now().strftime("%H%M%S")

    paths: List[str] = []
    for i in range(count):
        bpm = preset["bpms"][i % len(preset["bpms"])]
        root = preset["roots"][i % len(preset["roots"])]
        key_lbl = preset["keys"][i % len(preset["keys"])]
        title = preset["titles"][i % len(preset["titles"])]
        fname = f"{i + 1:02d}_{title}_{genre_slug}_{int(bpm)}bpm_{key_lbl}_{dur_tag}_{ts_tag}.wav"
        fpath = os.path.join(output_dir, fname)

        if overwrite or not os.path.exists(fpath):
            audio = _synthesize_genre_track(
                bpm=bpm,
                root_midi=root,
                scale_intervals=preset["scale"],
                duration_sec=duration_sec,
                bright=preset["bright"],
                acid_drive=preset["acid"],
                drum_style=preset["drum_style"],
                clap_level=preset["clap"],
                arp_level=preset["arp"],
                pad_level=preset["pad"],
                seed=100 + i * 97 + int(duration_sec) + (abs(hash(genre)) % 1000),
            )
            tmp_p = fpath + ".tmp"
            try:
                sf.write(tmp_p, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
                os.replace(tmp_p, fpath)
            except Exception:
                try:
                    if os.path.exists(tmp_p):
                        os.remove(tmp_p)
                except OSError:
                    pass
                raise
        paths.append(fpath)
    return paths


def generate_demo_wav_pack(output_dir: str) -> List[str]:
    """Backwards-compatible 4-track ~46s Minimal Techno pack (used by unit tests)."""
    os.makedirs(output_dir, exist_ok=True)
    preset = GENRE_PRESETS["Minimal Techno"]
    specs = [
        ("01_Minimal_Pulse_122bpm_Am.wav", 122.0, 45, 0.35, 0.25, 101),
        ("02_Deep_Berlin_Groove_124bpm_Em.wav", 124.0, 40, 0.55, 0.45, 202),
        ("03_Hypnotic_Acid_Line_126bpm_Bm.wav", 126.0, 47, 0.72, 0.75, 303),
        ("04_Afterhours_Sub_124bpm_Dm.wav", 124.0, 38, 0.40, 0.30, 404),
    ]
    paths: List[str] = []
    for fname, bpm, root, bright, acid, seed in specs:
        fpath = os.path.join(output_dir, fname)
        if not os.path.exists(fpath):
            audio = _synthesize_genre_track(
                bpm=bpm,
                root_midi=root,
                scale_intervals=preset["scale"],
                duration_sec=46.5,
                bright=bright,
                acid_drive=acid,
                drum_style="four_on_floor",
                clap_level=0.18,
                arp_level=0.25,
                pad_level=0.50,
                seed=seed,
            )
            tmp_p = fpath + ".tmp"
            try:
                sf.write(tmp_p, audio, SAMPLE_RATE, subtype="PCM_16", format="WAV")
                os.replace(tmp_p, fpath)
            except Exception:
                try:
                    if os.path.exists(tmp_p):
                        os.remove(tmp_p)
                except OSError:
                    pass
                raise
        paths.append(fpath)
    return paths
