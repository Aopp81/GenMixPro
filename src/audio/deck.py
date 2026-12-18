"""Real-time DJ Deck DSP: Cubic Hermite resampling, click-free looping, micro-crossfaded cues/seeks,
Beatjump, Hold-to-Audition CUE, 4-beat bar phase, LR4 Isolator EQ, and Combo Filter."""

from __future__ import annotations

import math
import threading
from typing import Dict, Optional
import numpy as np

from ..models import CUE_COLORS, CuePoint, SAMPLE_RATE, TrackInfo
from .dsp_filters import BipolarComboFilter, IsolatorEQ3Band


def _cubic_hermite_read(audio: np.ndarray, indices: np.ndarray, total: int) -> np.ndarray:
    """Vectorized 4-point Catmull-Rom Cubic Hermite stereo interpolation."""
    i1 = np.floor(indices).astype(np.int64)
    t = (indices - i1).astype(np.float32)[:, None]

    i0 = np.clip(i1 - 1, 0, total - 1)
    i1c = np.clip(i1, 0, total - 1)
    i2 = np.clip(i1 + 1, 0, total - 1)
    i3 = np.clip(i1 + 2, 0, total - 1)

    p0 = audio[i0]
    p1 = audio[i1c]
    p2 = audio[i2]
    p3 = audio[i3]

    t2 = t * t
    t3 = t2 * t
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * t
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
    )


class DeckDSP:
    """Single stereo DJ Deck processed in real time inside the audio callback."""

    def __init__(self, deck_id: str, fs: int = SAMPLE_RATE) -> None:
        self.deck_id = deck_id  # "A" or "B"
        self.fs = fs
        self._lock = threading.RLock()

        # Loaded audio buffer: float32 stereo shape (N, 2)
        self._audio: Optional[np.ndarray] = None
        self._total_samples: int = 0
        self.track: Optional[TrackInfo] = None

        # Playback state
        self.playing: bool = False
        self.position: float = 0.0
        self.cue_point_sample: float = 0.0
        self._cue_holding: bool = False

        # Tempo & Pitch
        self.pitch_percent: float = 0.0
        self.pitch_range: float = 16.0
        self.temp_bend: float = 0.0
        self.phase_nudge: float = 0.0  # Gentle sync phase-lock micro-nudge
        self.sync_enabled: bool = False
        self.is_master: bool = (deck_id == "A")

        # Looping
        self.loop_active: bool = False
        self.loop_beats: float = 4.0
        self.loop_start: float = 0.0
        self.loop_end: float = 0.0

        # 8 Hot Cues
        self.hot_cues: Dict[int, CuePoint] = {}

        # Channel Strip Mixer Controls
        self.gain_db: float = 0.0
        self.auto_gain_db: float = 0.0
        self.eq_low: float = 0.0
        self.eq_mid: float = 0.0
        self.eq_high: float = 0.0
        self.kill_low: bool = False
        self.kill_mid: bool = False
        self.kill_high: bool = False
        self.filter_val: float = 0.0
        self.fader: float = 1.0
        self.pfl_enabled: bool = False  # Headphone Cue / PFL toggle

        # DSP Processors
        self.eq = IsolatorEQ3Band(fs=fs)
        self.combo_filter = BipolarComboFilter(fs=fs)

        # Live Metering & Pre-Fader Listen (PFL) buffer for 4-channel DJ headphone cueing
        self.peak_l: float = 0.0
        self.peak_r: float = 0.0
        self.last_pfl_block: Optional[np.ndarray] = None

        # Smooth gain/fader/envelope states (eliminate zipper noise & jump clicks!)
        self._play_env: float = 0.0
        self._smooth_gain_lin: float = 1.0
        self._smooth_fader_gain: float = 1.0
        self._jump_tail: Optional[np.ndarray] = None
        self._jump_fade_pos: int = 0
        self._loop_has_wrapped: bool = False
        self.user_positioned: bool = False
        self._needs_dsp_reset: bool = False
        self._cues_user_customized: bool = False
        # Cached elastic/kick-locked beatgrid (sorted seconds) + Beat-1 bar downbeat index mod 4
        self._beat_grid: Optional[np.ndarray] = None
        self._downbeat_idx: int = 0

    @staticmethod
    def _build_beat_grid_cache(track: Optional[TrackInfo]) -> tuple[Optional[np.ndarray], int]:
        """Build validated float64 beatgrid array and Beat-1 index mod 4 outside the real-time lock."""
        if track is None or track.analysis is None:
            return None, 0
        an = track.analysis
        if not an.beat_times or len(an.beat_times) < 4:
            return None, 0
        arr = np.asarray(an.beat_times, dtype=np.float64)
        if arr.ndim != 1 or not np.all(np.isfinite(arr)):
            return None, 0
        if np.any(np.diff(arr) <= 0.10):
            return None, 0
        offset = float(an.downbeat_offset) if math.isfinite(an.downbeat_offset) else float(arr[0])
        db_idx = int(np.argmin(np.abs(arr - offset))) % 4
        return arr, db_idx

    # ------------------------------------------------------------------
    # Track Loading & Metadata (zero heavy copy inside lock!)
    # ------------------------------------------------------------------
    def load_audio(self, track: TrackInfo, stereo_audio: np.ndarray, saved_cues: Optional[Dict[int, CuePoint]] = None) -> None:
        """Prepare contiguous float32 stereo audio outside lock, then swap state atomically."""
        arr = np.asarray(stereo_audio, dtype=np.float32)
        if arr.ndim == 1:
            arr = np.repeat(arr[:, None], 2, axis=1)
        elif arr.ndim == 2 and arr.shape[1] == 1:
            arr = np.repeat(arr, 2, axis=1)
        elif arr.ndim == 2 and arr.shape[1] > 2:
            arr = arr[:, :2]
        elif arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Expected stereo audio (N, 2), got shape {arr.shape}")
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=1.0, neginf=-1.0)
        buf = np.ascontiguousarray(arr, dtype=np.float32)
        total = int(buf.shape[0])

        new_cues: Dict[int, CuePoint] = {}
        cue_sample = 0.0
        auto_gain = 0.0
        user_customized = saved_cues is not None
        if saved_cues is not None:
            new_cues = dict(saved_cues)
        if track.analysis is not None:
            ag = float(track.analysis.auto_gain_db)
            auto_gain = float(np.clip(ag, -12.0, 9.0)) if math.isfinite(ag) else 0.0
            if not user_customized and not new_cues:
                an = track.analysis
                if an.mix_in_sec > 0.0:
                    new_cues[0] = CuePoint(0, an.mix_in_sec, "MIX IN", CUE_COLORS[0])
                    cue_sample = an.mix_in_sec * self.fs
                else:
                    new_cues[0] = CuePoint(0, 0.0, "START", CUE_COLORS[0])
                if an.peak_sec > 1.0:
                    new_cues[2] = CuePoint(2, an.peak_sec, "PEAK", CUE_COLORS[2])
                if an.mix_out_sec > 1.0:
                    new_cues[4] = CuePoint(4, an.mix_out_sec, "MIX OUT", CUE_COLORS[4])

        grid_arr, db_idx = self._build_beat_grid_cache(track)

        with self._lock:
            if self._play_env >= 0.001:
                self._capture_jump_tail(288)
            elif self._jump_tail is None:
                self._jump_tail = None
            self.playing = False
            self._cue_holding = False
            self._play_env = 0.0
            self.last_pfl_block = None
            self._audio = buf
            self._total_samples = total
            self.track = track
            self._beat_grid = grid_arr
            self._downbeat_idx = db_idx
            self.position = 0.0
            self.cue_point_sample = float(np.clip(cue_sample, 0.0, max(0, total - 2)))
            self.loop_active = False
            self._loop_has_wrapped = False
            self.loop_start = 0.0
            self.loop_end = 0.0
            self.pitch_percent = 0.0
            self.temp_bend = 0.0
            self.phase_nudge = 0.0
            self.sync_enabled = False
            self.auto_gain_db = auto_gain
            self.hot_cues = new_cues
            self._cues_user_customized = user_customized
            self.user_positioned = False
            self._needs_dsp_reset = True

    def apply_analysis_cues(self) -> None:
        """Populate smart cue markers, elastic beatgrid cache, and auto-gain when background analysis finishes."""
        grid_arr, db_idx = self._build_beat_grid_cache(self.track)
        with self._lock:
            if not self.track or not self.track.analysis:
                return
            an = self.track.analysis
            self._beat_grid = grid_arr
            self._downbeat_idx = db_idx
            ag = float(an.auto_gain_db)
            self.auto_gain_db = float(np.clip(ag, -12.0, 9.0)) if math.isfinite(ag) else 0.0
            if not self.hot_cues and not self._cues_user_customized:
                if math.isfinite(an.mix_in_sec) and an.mix_in_sec > 0.0:
                    self.hot_cues[0] = CuePoint(0, an.mix_in_sec, "MIX IN", CUE_COLORS[0])
                    if not self.playing and not self.user_positioned and self.position < 10.0:
                        self.cue_point_sample = float(
                            np.clip(an.mix_in_sec * self.fs, 0.0, max(0, self._total_samples - 2))
                        )
                else:
                    self.hot_cues[0] = CuePoint(0, 0.0, "START", CUE_COLORS[0])
                if math.isfinite(an.peak_sec) and an.peak_sec > 1.0:
                    self.hot_cues[2] = CuePoint(2, an.peak_sec, "PEAK", CUE_COLORS[2])
                if math.isfinite(an.mix_out_sec) and an.mix_out_sec > 1.0:
                    self.hot_cues[4] = CuePoint(4, an.mix_out_sec, "MIX OUT", CUE_COLORS[4])

    @property
    def is_loaded(self) -> bool:
        return self._audio is not None and self._total_samples >= 4

    @property
    def duration_sec(self) -> float:
        return self._total_samples / float(self.fs)

    @property
    def position_sec(self) -> float:
        return self.position / float(self.fs)

    @property
    def base_bpm(self) -> float:
        if self.track and self.track.analysis and self.track.analysis.bpm > 20:
            return float(self.track.analysis.bpm)
        return 124.0

    @property
    def playback_rate(self) -> float:
        rate = 1.0 + (self.pitch_percent / 100.0) + self.temp_bend + self.phase_nudge
        return max(0.35, min(2.0, rate))

    @property
    def local_bpm(self) -> float:
        """Instantaneous 1-bar smoothed native BPM at the playhead (equals base_bpm on constant grids,
        and seamlessly tracks tempo drift on elastic AI/live tracks without single-beat pitch wobble)."""
        return self._beat_position_info()[1]

    @property
    def effective_bpm(self) -> float:
        return self.local_bpm * self.playback_rate

    def set_target_bpm(self, target_bpm: float) -> None:
        base = self.local_bpm
        if base <= 1.0 or not math.isfinite(target_bpm) or target_bpm <= 1.0:
            return
        ratio = target_bpm / base
        while ratio > 1.45:
            ratio *= 0.5
        while ratio < 0.68:
            ratio *= 2.0
        pct = (ratio - 1.0) * 100.0
        self.pitch_percent = float(np.clip(pct, -50.0, 50.0))

    # ------------------------------------------------------------------
    # Micro-Crossfade Helper (de-clicks all live position jumps!)
    # ------------------------------------------------------------------
    def _capture_jump_tail(self, fade_len: int = 288) -> None:
        """Capture raised-cosine tail from current playhead (blending any active tail cleanly) so jumps never click."""
        if self._audio is None or self._total_samples < 4 or fade_len < 2:
            return
        # Gate on actual live envelope (_play_env), not `self.playing`, so paused->play or play->pause races never click!
        if self._play_env < 0.001:
            return
        idx = self.position + np.arange(fade_len, dtype=np.float64) * self.playback_rate
        idx = np.clip(idx, 0.0, self._total_samples - 2.0)
        tail = (_cubic_hermite_read(self._audio, idx, self._total_samples) * float(self._play_env)).astype(np.float32)

        # If a previous jump crossfade is still in progress (e.g. rapid scrubbing/rewinding),
        # capture the exact sample-aligned blended continuation signal so there is ZERO amplitude snap!
        if self._jump_tail is not None and self._jump_fade_pos < self._jump_tail.shape[0]:
            old_len = self._jump_tail.shape[0]
            rem = old_len - self._jump_fade_pos
            k_ov = min(fade_len, rem)
            if k_ov > 0:
                u_old = (
                    (self._jump_fade_pos + np.arange(k_ov, dtype=np.float32)) / float(max(1, old_len - 1))
                )[:, None]
                t_in_old = 0.5 * (1.0 - np.cos(math.pi * u_old))
                tail[:k_ov] = tail[:k_ov] * t_in_old + self._jump_tail[self._jump_fade_pos : self._jump_fade_pos + k_ov]

        u_new = (np.arange(fade_len, dtype=np.float32) / float(max(1, fade_len - 1)))[:, None]
        w = 0.5 * (1.0 + np.cos(math.pi * u_new))
        self._jump_tail = (tail * w).astype(np.float32)
        self._jump_fade_pos = 0

    def clear_user_positioned(self) -> None:
        with self._lock:
            self.user_positioned = False

    # ------------------------------------------------------------------
    # Transport, CUE Hold-to-Audition, Beatjump, Hot Cues & Looping
    # ------------------------------------------------------------------
    def toggle_play(self) -> None:
        with self._lock:
            if not self.is_loaded:
                return
            self._cue_holding = False
            if self.position >= self._total_samples - 2:
                self.position = 0.0
                self.user_positioned = False
            self.playing = not self.playing

    def play(self) -> None:
        with self._lock:
            if self.is_loaded:
                self._cue_holding = False
                if self.position >= self._total_samples - 2:
                    self.position = 0.0
                    self.user_positioned = False
                self.playing = True

    def pause(self) -> None:
        with self._lock:
            self._cue_holding = False
            self.playing = False

    def cue_press(self, user_initiated: bool = True) -> None:
        """Traktor CUE press: if playing, fade-stop & jump to cue; if paused at cue, hold-audition; else set cue."""
        with self._lock:
            if not self.is_loaded:
                return
            if self.playing:
                self._capture_jump_tail(288)
                self.playing = False
                self._play_env = 0.0
                self.position = float(np.clip(self.cue_point_sample, 0.0, max(0, self._total_samples - 2)))
                if user_initiated:
                    self.user_positioned = True
            elif abs(self.position - self.cue_point_sample) < self.fs * 0.08:
                # Paused at cue point -> hold-to-audition!
                self._cue_holding = True
                self.playing = True
            else:
                self.cue_point_sample = self.position
                if user_initiated:
                    self.user_positioned = True

    def cue_release(self, user_initiated: bool = True) -> None:
        """If holding CUE to audition (and PLAY wasn't latched), return cleanly to cue_point_sample."""
        with self._lock:
            if self._cue_holding:
                self._cue_holding = False
                self._capture_jump_tail(288)
                self.playing = False
                self._play_env = 0.0
                self.position = float(np.clip(self.cue_point_sample, 0.0, max(0, self._total_samples - 2)))
                if user_initiated:
                    self.user_positioned = True

    def cue_action(self, user_initiated: bool = True) -> None:
        """Single-click CUE fallback (preserves backwards compatibility with tests/shortcuts)."""
        with self._lock:
            if not self.is_loaded:
                return
            if self.playing:
                self._capture_jump_tail(288)
                self.playing = False
                self._play_env = 0.0
                self.position = float(np.clip(self.cue_point_sample, 0.0, max(0, self._total_samples - 2)))
                if user_initiated:
                    self.user_positioned = True
            else:
                self.cue_point_sample = self.position
                if user_initiated:
                    self.user_positioned = True

    def seek_seconds(self, sec: float, user_initiated: bool = False) -> None:
        with self._lock:
            if not self.is_loaded:
                return
            self._capture_jump_tail(288)
            new_pos = float(np.clip(sec * self.fs, 0.0, max(0, self._total_samples - 2)))
            self.position = new_pos
            if user_initiated:
                self.user_positioned = True
            # Disengage loop if user explicitly seeks outside the active loop
            if self.loop_active and (new_pos < self.loop_start or new_pos >= self.loop_end):
                self.loop_active = False
            self._loop_has_wrapped = False

    def nudge_seconds(self, delta_sec: float, user_initiated: bool = False) -> None:
        with self._lock:
            if not self.is_loaded:
                return
            self._capture_jump_tail(192)
            new_pos = float(np.clip(self.position + delta_sec * self.fs, 0.0, max(0, self._total_samples - 2)))
            self.position = new_pos
            if user_initiated:
                self.user_positioned = True
            if self.loop_active and (new_pos < self.loop_start or new_pos >= self.loop_end):
                self.loop_active = False
                self._loop_has_wrapped = False

    def beatjump(self, beats: float, user_initiated: bool = False) -> None:
        """Jump forward/backward by exact beats while preserving phase (Traktor Beatjump)."""
        with self._lock:
            if not self.is_loaded:
                return
            b_rel, loc_bpm = self._beat_position_info()
            beat_sec = 60.0 / loc_bpm
            self._capture_jump_tail(288)
            delta = beats * beat_sec * self.fs
            if self.loop_active:
                loop_len = self.loop_end - self.loop_start
                max_start = max(0.0, float(self._total_samples - 2) - loop_len)
                new_ls = float(np.clip(self.loop_start + delta, 0.0, max_start))
                eff_delta = new_ls - self.loop_start
                self.loop_start = new_ls
                self.loop_end = min(float(self._total_samples - 2), new_ls + loop_len)
                self.position = float(np.clip(self.position + eff_delta, self.loop_start, max(self.loop_start, self.loop_end - 1.0)))
                self._loop_has_wrapped = False
            else:
                new_sec = self._time_for_beat_rel(b_rel + beats)
                new_pos = float(np.clip(new_sec * self.fs, 0.0, max(0, self._total_samples - 2)))
                self.position = new_pos
            if user_initiated:
                self.user_positioned = True

    def trigger_hot_cue(self, idx: int, auto_play: bool = True, user_initiated: bool = False) -> None:
        with self._lock:
            if not self.is_loaded or idx < 0 or idx > 7:
                return
            if idx in self.hot_cues:
                self._capture_jump_tail(288)
                new_pos = float(np.clip(self.hot_cues[idx].time_sec * self.fs, 0.0, max(0, self._total_samples - 2)))
                self.position = new_pos
                if user_initiated:
                    self.user_positioned = True
                if self.loop_active and (new_pos < self.loop_start or new_pos >= self.loop_end):
                    self.loop_active = False
                self._loop_has_wrapped = False
                if auto_play:
                    self._cue_holding = False
                    self.playing = True
            else:
                self.hot_cues[idx] = CuePoint(
                    index=idx,
                    time_sec=self.position_sec,
                    name=f"CUE {idx + 1}",
                    color=CUE_COLORS[idx % len(CUE_COLORS)],
                )
                self._cues_user_customized = True

    def clear_hot_cue(self, idx: int) -> None:
        with self._lock:
            self.hot_cues.pop(idx, None)
            self._cues_user_customized = True

    def set_loop(self, beats: Optional[float] = None, active: Optional[bool] = None) -> None:
        """Activate/toggle beat-quantized loop at playhead."""
        # Prepare beat_times array outside real-time lock to avoid priority inversion
        trk = self.track
        bt_arr = (
            np.asarray(trk.analysis.beat_times, dtype=np.float64)
            if (trk and trk.analysis and trk.analysis.beat_times)
            else None
        )
        with self._lock:
            if not self.is_loaded:
                return
            if beats is not None:
                self.loop_beats = float(np.clip(beats, 0.25, 32.0))
            if active is None:
                self.loop_active = not self.loop_active
            else:
                self.loop_active = active

            if self.loop_active:
                _, loc_bpm = self._beat_position_info()
                beat_sec = 60.0 / loc_bpm
                start_sec = self.position_sec
                grid = self._beat_grid if self._beat_grid is not None else bt_arr
                if grid is not None and grid.size > 0:
                    nearest_idx = int(np.argmin(np.abs(grid - start_sec)))
                    if abs(float(grid[nearest_idx]) - start_sec) < beat_sec * 0.35:
                        start_sec = float(grid[nearest_idx])
                self.loop_start = float(np.clip(start_sec * self.fs, 0.0, max(0, self._total_samples - 512)))
                loop_len = self.loop_beats * beat_sec * self.fs
                self.loop_end = float(min(self._total_samples - 2, self.loop_start + max(512.0, loop_len)))
                self._loop_has_wrapped = False
            else:
                self._loop_has_wrapped = False

    def set_loop_length(self, beats: float) -> None:
        """Change loop length in beats while preserving existing loop_start (no unintended jump)."""
        with self._lock:
            self.loop_beats = float(np.clip(beats, 0.25, 32.0))
            if self.loop_active and self.is_loaded:
                _, loc_bpm = self._beat_position_info(self.loop_start / float(self.fs))
                beat_sec = 60.0 / loc_bpm
                loop_len = self.loop_beats * beat_sec * self.fs
                self.loop_end = float(min(self._total_samples - 2, self.loop_start + max(512.0, loop_len)))
                l_len = self.loop_end - self.loop_start
                if l_len > 256.0 and self.position >= self.loop_end:
                    self._capture_jump_tail(192)
                    self.position = self.loop_start + math.fmod(self.position - self.loop_start, l_len)
                    self._loop_has_wrapped = False

    def resize_loop(self, factor: float) -> None:
        self.set_loop_length(self.loop_beats * factor)

    # ------------------------------------------------------------------
    # Elastic & Constant Beat / Bar Phase Helpers
    # ------------------------------------------------------------------
    def _beat_position_info(self, pos_sec: Optional[float] = None) -> tuple[float, float]:
        """Return (fractional_beat_relative_to_bar1, smoothed_local_bpm) in O(log N)."""
        t = self.position_sec if pos_sec is None else float(pos_sec)
        grid = self._beat_grid
        base_bpm = self.base_bpm
        if grid is not None and grid.size >= 4:
            db_idx = self._downbeat_idx
            i = int(np.searchsorted(grid, t, side="right")) - 1
            if i < 0:
                b_sec = float(np.clip(grid[1] - grid[0], 0.25, 1.2))
                b_float = (t - float(grid[0])) / b_sec
                loc_bpm = float(np.clip(60.0 / b_sec, 50.0, 220.0))
            elif i >= grid.size - 1:
                b_sec = float(np.clip(grid[-1] - grid[-2], 0.25, 1.2))
                b_float = float(grid.size - 1) + (t - float(grid[-1])) / b_sec
                loc_bpm = float(np.clip(60.0 / b_sec, 50.0, 220.0))
            else:
                span = max(0.10, float(grid[i + 1] - grid[i]))
                b_float = float(i) + (t - float(grid[i])) / span
                # 4-beat moving window averages out micro-swing while following real tempo drift cleanly
                lo = max(0, i - 1)
                hi = min(grid.size - 1, i + 3)
                avg_span = float(grid[hi] - grid[lo]) / float(max(1, hi - lo))
                loc_bpm = float(np.clip(60.0 / max(0.15, avg_span), 50.0, 220.0))
            return b_float - float(db_idx), loc_bpm

        beat_sec = 60.0 / base_bpm
        offset = self.track.analysis.downbeat_offset if (self.track and self.track.analysis) else 0.0
        return (t - offset) / beat_sec, base_bpm

    def _time_for_beat_rel(self, target_b_rel: float) -> float:
        """Convert a fractional beat index relative to Beat-1 back to track seconds."""
        grid = self._beat_grid
        if grid is not None and grid.size >= 4:
            idx_f = target_b_rel + float(self._downbeat_idx)
            if idx_f <= 0.0:
                b_sec = float(np.clip(grid[1] - grid[0], 0.25, 1.2))
                return float(grid[0]) + idx_f * b_sec
            if idx_f >= grid.size - 1:
                b_sec = float(np.clip(grid[-1] - grid[-2], 0.25, 1.2))
                return float(grid[-1]) + (idx_f - float(grid.size - 1)) * b_sec
            i0 = int(math.floor(idx_f))
            frac = idx_f - i0
            return float(grid[i0]) + frac * float(grid[i0 + 1] - grid[i0])

        beat_sec = 60.0 / self.base_bpm
        offset = self.track.analysis.downbeat_offset if (self.track and self.track.analysis) else 0.0
        return offset + target_b_rel * beat_sec

    def beat_phase(self) -> float:
        """Return fractional single-beat phase [0.0, 1.0) on the kick-locked/elastic grid."""
        b_rel, _ = self._beat_position_info()
        return float(b_rel % 1.0)

    def bar_beat_phase(self) -> float:
        """Return fractional 4-beat bar phase [0.0, 4.0) so Beat 1 & claps (2 & 4) stay aligned."""
        b_rel, _ = self._beat_position_info()
        return float(b_rel % 4.0)

    def bar_beat_position(self) -> tuple[int, int, float]:
        """Return (bar_1based, beat_1to4, frac_0to1) for Traktor Bar.Beat display."""
        b_rel, _ = self._beat_position_info()
        total_beats = max(0.0, b_rel)
        b_int = int(math.floor(total_beats))
        frac = total_beats - b_int
        bar = (b_int // 4) + 1
        beat_in_bar = (b_int % 4) + 1
        return bar, beat_in_bar, frac

    def _align_phase_unlocked(self, target_phase: float, align_bar: bool = False) -> None:
        """Internal phase alignment (caller MUST hold self._lock)."""
        if not self.is_loaded:
            return
        b_rel, _ = self._beat_position_info()
        max_sec = max(0.0, float(self._total_samples - 2) / float(self.fs))

        if align_bar:
            curr_bar = b_rel % 4.0
            diff = (target_phase % 4.0) - curr_bar
            if diff > 2.0:
                diff -= 4.0
            elif diff < -2.0:
                diff += 4.0
            new_b_rel = b_rel + diff
            new_sec = self._time_for_beat_rel(new_b_rel)
            if new_sec < 0.0:
                new_sec = self._time_for_beat_rel(new_b_rel + 4.0)
            elif new_sec > max_sec:
                new_sec = self._time_for_beat_rel(new_b_rel - 4.0)
        else:
            curr = b_rel % 1.0
            diff = (target_phase % 1.0) - curr
            if diff > 0.5:
                diff -= 1.0
            elif diff < -0.5:
                diff += 1.0
            new_b_rel = b_rel + diff
            new_sec = self._time_for_beat_rel(new_b_rel)
            if new_sec < 0.0:
                new_sec = self._time_for_beat_rel(new_b_rel + 1.0)
            elif new_sec > max_sec:
                new_sec = self._time_for_beat_rel(new_b_rel - 1.0)

        self._capture_jump_tail(128)
        new_pos = float(np.clip(new_sec * self.fs, 0.0, max(0.0, float(self._total_samples - 2))))
        self.position = new_pos
        if self.loop_active and (new_pos < self.loop_start or new_pos >= self.loop_end):
            self.loop_active = False
        self._loop_has_wrapped = False

    def align_phase_to(self, target_phase: float, align_bar: bool = False) -> None:
        """Phase-align to target_phase ([0, 1) beat or [0, 4) bar); never clamps off-beat at 0/EOF."""
        with self._lock:
            self._align_phase_unlocked(target_phase, align_bar=align_bar)

    # ------------------------------------------------------------------
    # Real-Time Audio Rendering (called from audio thread)
    # ------------------------------------------------------------------
    def render_block(self, frames: int) -> np.ndarray:
        """Render `frames` stereo float32 samples with Cubic Hermite interp, LR4 EQ, SVF filter & ramps."""
        out = np.zeros((frames, 2), dtype=np.float32)
        if frames <= 0:
            return out

        with self._lock:
            # Defer DSP reset until any active stop-tail from the previous track finishes draining!
            if self._needs_dsp_reset and self._jump_tail is None:
                self._needs_dsp_reset = False
                self.eq.reset()
                self.combo_filter.reset()

            audio = self._audio
            total = self._total_samples
            if audio is None or total < 4:
                self.last_pfl_block = None
                self.peak_l *= 0.8
                self.peak_r *= 0.8
                return out

            target_env = 1.0 if self.playing else 0.0
            if target_env == 0.0 and self._play_env < 0.001 and self._jump_tail is None:
                # Sync smoothers while silent so starting at fader=0 or cut EQ never leaks a stale-gain burst!
                t_gain = float(10.0 ** ((self.gain_db + self.auto_gain_db) / 20.0))
                self._smooth_gain_lin = t_gain if math.isfinite(t_gain) else 1.0
                fv = float(self.fader) if math.isfinite(self.fader) else 0.0
                self._smooth_fader_gain = float(np.clip(fv, 0.0, 1.0)) ** 1.5
                self.eq.sync_to_target(
                    self.eq_low, self.eq_mid, self.eq_high, self.kill_low, self.kill_mid, self.kill_high
                )
                self.combo_filter.sync_to_target(self.filter_val)
                self.last_pfl_block = None
                self.peak_l *= 0.8
                self.peak_r *= 0.8
                return out

            rate = self.playback_rate
            pos = self.position
            loop_active = self.loop_active and (self.loop_end - self.loop_start > 256.0)
            l_start = self.loop_start
            l_end = self.loop_end
            was_wrapped = self._loop_has_wrapped
            prev_play_env = self._play_env
            rendered_main = False

            if target_env > 0.0 or prev_play_env >= 0.001:
                rendered_main = True
                indices = pos + np.arange(frames, dtype=np.float64) * rate

                if loop_active:
                    l_len = l_end - l_start
                    over = indices >= l_end
                    did_wrap = bool(np.any(over))
                    if did_wrap:
                        indices[over] = l_start + np.mod(indices[over] - l_start, l_len)
                        self._loop_has_wrapped = True
                    next_pos = pos + frames * rate
                    if next_pos >= l_end:
                        next_pos = l_start + math.fmod(next_pos - l_start, l_len)
                        self._loop_has_wrapped = True
                    self.position = next_pos

                    out = _cubic_hermite_read(audio, indices, total)

                    # Click-free POST-WRAP loop crossfade ONLY after a real wrap, clamped safely before EOF!
                    xfade = min(96.0, l_len * 0.25, max(0.0, (total - 2.0) - l_end))
                    if xfade >= 4.0 and (was_wrapped or did_wrap):
                        into_loop = indices - l_start
                        wrapped_mask = over if not was_wrapped else np.ones(frames, dtype=bool)
                        xf_mask = wrapped_mask & (into_loop >= 0.0) & (into_loop < xfade)
                        if np.any(xf_mask):
                            u = (into_loop[xf_mask] / xfade).astype(np.float32)
                            w_in = (0.5 - 0.5 * np.cos(math.pi * u))[:, None]  # 0 -> 1 smoothly
                            cont_idx = l_end + into_loop[xf_mask]
                            cont_audio = _cubic_hermite_read(audio, cont_idx, total)
                            out[xf_mask] = cont_audio * (1.0 - w_in) + out[xf_mask] * w_in
                else:
                    next_pos = pos + frames * rate
                    if next_pos >= total - 2:
                        valid_mask = indices < (total - 2)
                        valid_count = int(np.sum(valid_mask))
                        if valid_count > 0:
                            out[:valid_count] = _cubic_hermite_read(audio, indices[:valid_count], total)
                            # Short 32-sample tail fade prevents an EOF step click
                            f_eof = min(32, valid_count)
                            if f_eof >= 2:
                                eof_w = np.linspace(1.0, 0.0, f_eof, dtype=np.float32)[:, None]
                                out[valid_count - f_eof : valid_count] *= eof_w
                        self.position = float(total - 2)
                        self.playing = False
                        self.user_positioned = False
                        self._play_env = 0.0
                    else:
                        self.position = next_pos
                        out = _cubic_hermite_read(audio, indices, total)

                # Smooth start/stop fade envelope (avoid double-fading if _jump_tail crossfades a restart!)
                if self.playing or prev_play_env >= 0.001:
                    if target_env > 0.0 and prev_play_env < 0.001 and self._jump_tail is not None:
                        self._play_env = 1.0
                    elif abs(target_env - prev_play_env) > 0.0005 and self._play_env == prev_play_env:
                        env = np.linspace(prev_play_env, target_env, frames, dtype=np.float32)[:, None]
                        out *= env
                        self._play_env = target_env
                    elif target_env == 0.0 and self._play_env == prev_play_env:
                        out.fill(0.0)

            # Mix in de-click micro-crossfade tail if a live jump/cue just occurred
            if self._jump_tail is not None:
                tlen = self._jump_tail.shape[0]
                rem = tlen - self._jump_fade_pos
                k = min(frames, rem)
                if k > 0:
                    if rendered_main:
                        # Exact sample-indexed raised-cosine fade-in matching fade-out tail (unity sum!)
                        u_in = (
                            (self._jump_fade_pos + np.arange(k, dtype=np.float32)) / float(max(1, tlen - 1))
                        )[:, None]
                        t_in = 0.5 * (1.0 - np.cos(math.pi * u_in))
                        out[:k] = out[:k] * t_in + self._jump_tail[self._jump_fade_pos : self._jump_fade_pos + k]
                    else:
                        out[:k] += self._jump_tail[self._jump_fade_pos : self._jump_fade_pos + k]
                    self._jump_fade_pos += k
                if self._jump_fade_pos >= tlen:
                    self._jump_tail = None
                    if self._needs_dsp_reset:
                        self._needs_dsp_reset = False
                        self.eq.reset()
                        self.combo_filter.reset()

            # Snapshot mixer strip params before releasing real-time transport lock
            gain_db = self.gain_db
            auto_gain_db = self.auto_gain_db
            eq_low, eq_mid, eq_high = self.eq_low, self.eq_mid, self.eq_high
            kill_low, kill_mid, kill_high = self.kill_low, self.kill_mid, self.kill_high
            filter_val = self.filter_val
            pfl_enabled = self.pfl_enabled
            fader_val = self.fader

        # DSP stage runs lock-free (audio thread owns EQ/filter state exclusively!)
        target_gain_lin = float(10.0 ** ((gain_db + auto_gain_db) / 20.0))
        if not math.isfinite(target_gain_lin):
            target_gain_lin = 1.0
        if abs(target_gain_lin - self._smooth_gain_lin) > 1e-4:
            g_ramp = np.linspace(self._smooth_gain_lin, target_gain_lin, frames, dtype=np.float32)[:, None]
            out *= g_ramp
            self._smooth_gain_lin = target_gain_lin
        elif abs(target_gain_lin - 1.0) > 1e-4:
            out *= target_gain_lin

        # 24 dB/oct Flat-Summing LR4 3-Band Isolator Kill EQ
        out = self.eq.process(
            out,
            eq_low,
            eq_mid,
            eq_high,
            kill_low,
            kill_mid,
            kill_high,
        )

        # Sub-Blocked Bipolar Resonant Combo Filter
        out = self.combo_filter.process(out, filter_val)

        # Save Pre-Fader Listen (PFL) stereo audio for 4-channel DJ controller headphones!
        self.last_pfl_block = out.copy() if pfl_enabled else None

        # Smoothed Channel Volume Fader (zero zipper noise!)
        fv_safe = float(fader_val) if math.isfinite(fader_val) else 0.0
        target_fader = float(np.clip(fv_safe, 0.0, 1.0)) ** 1.5
        if abs(target_fader - self._smooth_fader_gain) > 1e-4:
            f_ramp = np.linspace(self._smooth_fader_gain, target_fader, frames, dtype=np.float32)[:, None]
            out *= f_ramp
            self._smooth_fader_gain = target_fader
        elif abs(target_fader - 1.0) > 1e-4:
            out *= target_fader

        # Update channel peak meters
        self.peak_l = max(self.peak_l * 0.78, float(np.max(np.abs(out[:, 0]))))
        self.peak_r = max(self.peak_r * 0.78, float(np.max(np.abs(out[:, 1]))))

        return out
