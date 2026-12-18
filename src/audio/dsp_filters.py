"""Stateful real-time DJ filters: Flat-Summing LR4 3-Band Kill EQ & Sub-Blocked Bipolar Combo Filter.

All filters preserve stereo state (`zi`) across blocks and ramp parameters smoothly
to prevent clicks, zipper noise, and crossover humps.
"""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import butter, sosfilt


def _biquad_lpf(fc: float, q: float, fs: float) -> np.ndarray:
    """Compute RBJ Resonant Low-Pass SOS row."""
    fc = max(25.0, min(fs * 0.46, fc))
    w0 = 2.0 * math.pi * fc / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.5, q))

    b0 = (1.0 - cos_w0) * 0.5
    b1 = 1.0 - cos_w0
    b2 = (1.0 - cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _biquad_hpf(fc: float, q: float, fs: float) -> np.ndarray:
    """Compute RBJ Resonant High-Pass SOS row."""
    fc = max(18.0, min(fs * 0.46, fc))
    w0 = 2.0 * math.pi * fc / fs
    cos_w0 = math.cos(w0)
    sin_w0 = math.sin(w0)
    alpha = sin_w0 / (2.0 * max(0.5, q))

    b0 = (1.0 + cos_w0) * 0.5
    b1 = -(1.0 + cos_w0)
    b2 = (1.0 + cos_w0) * 0.5
    a0 = 1.0 + alpha
    a1 = -2.0 * cos_w0
    a2 = 1.0 - alpha
    return np.array([[b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0]], dtype=np.float64)


def _allpass_matching_butter2(fc: float, fs: float) -> np.ndarray:
    """2nd-order all-pass filter matching the phase response of LR4(fc) = LP4(fc) + HP4(fc)."""
    lp2 = butter(2, fc / (fs * 0.5), btype="low", output="sos")
    a1 = float(lp2[0, 4])
    a2 = float(lp2[0, 5])
    # H_AP(z) = (a2 + a1 z^-1 + z^-2) / (1 + a1 z^-1 + a2 z^-2)
    return np.array([[a2, a1, 1.0, 1.0, a1, a2]], dtype=np.float64)


class IsolatorEQ3Band:
    """Traktor Z-ISO style 24 dB/oct 4th-order Linkwitz-Riley (LR4) 3-band Isolator EQ.

    Splits stereo audio at 260 Hz and 2400 Hz using cascaded 2nd-order Butterworth pairs
    (LR4) plus a matching 2nd-order all-pass on the Low band so:
      - At unity (0.0, 0.0, 0.0), Low + Mid + High sums mathematically flat (0.00 dB ripple!)
      - At -1.0 or Kill, each band achieves true full isolation (-inf dB) with crisp 24 dB/oct slopes.
    """

    def __init__(self, fs: int = 44100, low_fc: float = 260.0, high_fc: float = 2400.0) -> None:
        self.fs = fs
        nyq = fs * 0.5

        lp2_low = butter(2, low_fc / nyq, btype="low", output="sos")
        hp2_low = butter(2, low_fc / nyq, btype="high", output="sos")
        lp2_high = butter(2, high_fc / nyq, btype="low", output="sos")
        hp2_high = butter(2, high_fc / nyq, btype="high", output="sos")

        # LR4 = cascaded 2nd-order Butterworth sections (24 dB/oct, in-phase at crossover!)
        self.lp_low_sos = np.vstack([lp2_low, lp2_low])
        self.hp_low_sos = np.vstack([hp2_low, hp2_low])
        self.ap_low_sos = _allpass_matching_butter2(high_fc, fs)
        self.lp_high_sos = np.vstack([lp2_high, lp2_high])
        self.hp_high_sos = np.vstack([hp2_high, hp2_high])

        self._g_low = 1.0
        self._g_mid = 1.0
        self._g_high = 1.0
        self.reset()

    def reset(self) -> None:
        self.zi_lp_low = np.zeros((self.lp_low_sos.shape[0], 2, 2), dtype=np.float64)
        self.zi_hp_low = np.zeros((self.hp_low_sos.shape[0], 2, 2), dtype=np.float64)
        self.zi_ap_low = np.zeros((self.ap_low_sos.shape[0], 2, 2), dtype=np.float64)
        self.zi_lp_high = np.zeros((self.lp_high_sos.shape[0], 2, 2), dtype=np.float64)
        self.zi_hp_high = np.zeros((self.hp_high_sos.shape[0], 2, 2), dtype=np.float64)

    def sync_to_target(
        self,
        low_knob: float,
        mid_knob: float,
        high_knob: float,
        kill_low: bool = False,
        kill_mid: bool = False,
        kill_high: bool = False,
    ) -> None:
        """Snap smoothed band gains to targets while silent so playback start never leaks stale EQ."""
        self._g_low = self.knob_to_gain(low_knob, kill_low)
        self._g_mid = self.knob_to_gain(mid_knob, kill_mid)
        self._g_high = self.knob_to_gain(high_knob, kill_high)
        self.reset()

    @staticmethod
    def knob_to_gain(knob_val: float, killed: bool) -> float:
        """Convert normalized knob (-1.0..+1.0, 0.0 = unity) to linear band gain."""
        v = float(knob_val)
        if not math.isfinite(v):
            v = 0.0
        v = max(-1.0, min(1.0, v))
        if killed or v <= -0.98:
            return 0.0
        if v < 0.0:
            t = 1.0 + v
            return t * t
        return 10.0 ** ((v * 10.0) / 20.0)

    def process(
        self,
        block: np.ndarray,
        low_knob: float,
        mid_knob: float,
        high_knob: float,
        kill_low: bool = False,
        kill_mid: bool = False,
        kill_high: bool = False,
    ) -> np.ndarray:
        """Process stereo block (N, 2) and return float32 (N, 2)."""
        if block.shape[0] == 0:
            return block.astype(np.float32, copy=False)
        t_low = self.knob_to_gain(low_knob, kill_low)
        t_mid = self.knob_to_gain(mid_knob, kill_mid)
        t_high = self.knob_to_gain(high_knob, kill_high)

        x = block.astype(np.float64, copy=False)
        n = x.shape[0]

        # LR4 split: Low (<260 Hz) vs Rest (>260 Hz)
        low_raw, self.zi_lp_low = sosfilt(self.lp_low_sos, x, axis=0, zi=self.zi_lp_low)
        rest_band, self.zi_hp_low = sosfilt(self.hp_low_sos, x, axis=0, zi=self.zi_hp_low)

        # Phase-align Low band to match the upper 2400 Hz LR4 crossover all-pass shift
        low_band, self.zi_ap_low = sosfilt(self.ap_low_sos, low_raw, axis=0, zi=self.zi_ap_low)

        # LR4 split: Mid (260-2400 Hz) vs High (>2400 Hz)
        mid_band, self.zi_lp_high = sosfilt(self.lp_high_sos, rest_band, axis=0, zi=self.zi_lp_high)
        high_band, self.zi_hp_high = sosfilt(self.hp_high_sos, rest_band, axis=0, zi=self.zi_hp_high)

        # Exact flat-sum shortcut when unity and already settled
        if (
            abs(t_low - 1.0) < 1e-4
            and abs(t_mid - 1.0) < 1e-4
            and abs(t_high - 1.0) < 1e-4
            and abs(self._g_low - 1.0) < 1e-4
            and abs(self._g_mid - 1.0) < 1e-4
            and abs(self._g_high - 1.0) < 1e-4
        ):
            return (low_band + mid_band + high_band).astype(np.float32)

        g_l = np.linspace(self._g_low, t_low, n, dtype=np.float64)[:, None]
        g_m = np.linspace(self._g_mid, t_mid, n, dtype=np.float64)[:, None]
        g_h = np.linspace(self._g_high, t_high, n, dtype=np.float64)[:, None]

        self._g_low = t_low
        self._g_mid = t_mid
        self._g_high = t_high

        out = low_band * g_l + mid_band * g_m + high_band * g_h
        return out.astype(np.float32)


class BipolarComboFilter:
    """Traktor-style single-knob Bipolar Resonant Filter with 64-sample sub-block smoothing.

    Sweeps seamlessly across [-1.0, +1.0]:
      - 0.0 (|val| < 0.015): clean bypass with decayed state
      - < 0.0: Resonant Low-Pass Filter sweeping 19.5 kHz -> 65 Hz (zero-notch smooth Q ramp)
      - > 0.0: Resonant High-Pass Filter sweeping 22 Hz -> 11 kHz
    """

    def __init__(self, fs: int = 44100, resonance_q: float = 1.40) -> None:
        self.fs = fs
        self.q = resonance_q
        self._current_val = 0.0
        self._prev_wet = 0.0
        self.zi_lp = np.zeros((1, 2, 2), dtype=np.float64)
        self.zi_hp = np.zeros((1, 2, 2), dtype=np.float64)

    def reset(self) -> None:
        self.zi_lp.fill(0.0)
        self.zi_hp.fill(0.0)
        self._current_val = 0.0
        self._prev_wet = 0.0

    def sync_to_target(self, target_val: float) -> None:
        """Snap filter smoother to target while silent so start at non-zero filter never pops."""
        v = float(target_val)
        if not math.isfinite(v):
            v = 0.0
        v = max(-1.0, min(1.0, v))
        self.zi_lp.fill(0.0)
        self.zi_hp.fill(0.0)
        self._current_val = 0.0 if abs(v) < 0.015 else v
        self._prev_wet = min(1.0, max(0.0, (abs(self._current_val) - 0.005) / 0.035))

    @staticmethod
    def cutoff_hz(val: float) -> float:
        """Compute displayable cutoff frequency in Hz for a given knob value."""
        v = float(val)
        if not math.isfinite(v):
            return 0.0
        v = max(-1.0, min(1.0, v))
        if abs(v) < 0.015:
            return 0.0
        if v < 0.0:
            t = min(1.0, max(0.0, (abs(v) - 0.005) / 0.995))
            return 19500.0 * ((65.0 / 19500.0) ** (t ** 0.85))
        t = min(1.0, max(0.0, (v - 0.005) / 0.995))
        return 22.0 * ((11000.0 / 22.0) ** (t ** 1.05))

    def process(self, block: np.ndarray, target_val: float) -> np.ndarray:
        tv = float(target_val)
        if not math.isfinite(tv):
            tv = 0.0
        target_val = max(-1.0, min(1.0, tv))
        if block.shape[0] == 0:
            return block.astype(np.float32, copy=False)
        if abs(target_val) < 0.015 and abs(self._current_val) < 0.005 and self._prev_wet < 1e-4:
            self._current_val = 0.0
            self._prev_wet = 0.0
            self.zi_lp *= 0.7
            self.zi_hp *= 0.7
            return block

        eff_target = 0.0 if abs(target_val) < 0.015 else target_val
        x = block.astype(np.float64, copy=False)
        n = x.shape[0]
        out = np.empty_like(x)
        sub = 64  # ~1.45 ms sub-blocks eliminate 86 Hz zipper noise!

        pos = 0
        while pos < n:
            end = min(n, pos + sub)
            k = end - pos
            seg = x[pos:end]
            prev_val = self._current_val
            # Block-length-aware smooth exponential approach (~10 ms time constant)
            alpha = 1.0 - math.exp(-k / (0.010 * self.fs))
            val = prev_val + alpha * (eff_target - prev_val)
            self._current_val = val

            # Clean state reset when crossing zero between LPF and HPF
            if (prev_val < 0.0 < val) or (prev_val > 0.0 > val):
                self.zi_lp.fill(0.0)
                self.zi_hp.fill(0.0)
                self._prev_wet = 0.0

            abs_v = abs(val)
            wet = min(1.0, max(0.0, (abs_v - 0.005) / 0.035))
            if abs_v < 0.005 and self._prev_wet < 1e-4:
                out[pos:end] = seg
                self.zi_lp *= 0.8
                self.zi_hp *= 0.8
                self._prev_wet = 0.0
            elif val < 0.0 or (val == 0.0 and prev_val < 0.0):
                t = min(1.0, max(0.0, (abs_v - 0.005) / 0.995))
                fc = 19500.0 * ((65.0 / 19500.0) ** (t ** 0.85))
                q = 0.707 + (self.q - 0.707) * min(1.0, t * 2.2)
                sos = _biquad_lpf(fc, q, self.fs)
                y, self.zi_lp = sosfilt(sos, seg, axis=0, zi=self.zi_lp)
                self.zi_hp *= 0.7
                if abs(wet - self._prev_wet) > 1e-4:
                    w_r = np.linspace(self._prev_wet, wet, k, dtype=np.float64)[:, None]
                    out[pos:end] = seg * (1.0 - w_r) + y * w_r
                else:
                    out[pos:end] = seg * (1.0 - wet) + y * wet if wet < 1.0 else y
                self._prev_wet = wet
            else:
                t = min(1.0, max(0.0, (abs_v - 0.005) / 0.995))
                fc = 22.0 * ((11000.0 / 22.0) ** (t ** 1.05))
                q = 0.707 + (self.q - 0.707) * min(1.0, t * 2.2)
                sos = _biquad_hpf(fc, q, self.fs)
                y, self.zi_hp = sosfilt(sos, seg, axis=0, zi=self.zi_hp)
                self.zi_lp *= 0.7
                if abs(wet - self._prev_wet) > 1e-4:
                    w_r = np.linspace(self._prev_wet, wet, k, dtype=np.float64)[:, None]
                    out[pos:end] = seg * (1.0 - w_r) + y * w_r
                else:
                    out[pos:end] = seg * (1.0 - wet) + y * wet if wet < 1.0 else y
                self._prev_wet = wet

            pos = end

        return out.astype(np.float32)
