"""Real-time studio DJ FX Unit: Bandpassed Ping-Pong Echo, Diffused Hall Reverb,
Beatgrid-Synced Gater, Causal Stereo Jet Flanger, and Continuous Bitcrusher."""

from __future__ import annotations

import math
import numpy as np
from scipy.signal import lfilter


FX_PARAM_META = {
    "Echo Delay": ("DIV", "FDBK"),
    "Hall Reverb": ("DECAY", "DAMP"),
    "Beat Gater": ("RATE", "DUTY"),
    "Jet Flanger": ("RATE", "FDBK"),
    "Bitcrusher": ("DECIM", "BITS"),
}

ECHO_DIVISIONS = [0.25, 0.375, 0.5, 0.75, 1.0]
ECHO_DIV_LABELS = ["1/4", "3/8", "1/2", "3/4", "1 Beat"]


class FXUnit:
    """Assignable Traktor-style stereo FX Unit with smooth tail draining and equal-power wet/dry."""

    def __init__(self, name: str = "FX1", fs: int = 44100) -> None:
        self.name = name
        self.fs = fs
        self.enabled: bool = False
        self.fx_type: str = "Echo Delay"
        self.dry_wet: float = 0.35
        self.param1: float = 0.50
        self.param2: float = 0.45
        self.assign_a: bool = False
        self.assign_b: bool = False

        # Echo Delay ring buffer (2.5s stereo) + bandpass feedback filters + smooth delay crossfade
        self._delay_len = int(fs * 2.5)
        self._delay_buf = np.zeros((self._delay_len, 2), dtype=np.float32)
        self._delay_pos = 0
        self._last_delay_samps = int(0.5 * 0.5 * fs)
        # 1-pole HPF (~180 Hz) & LPF (~5.2 kHz) feedback states
        self._echo_lp_a = float(math.exp(-2.0 * math.pi * 5200.0 / fs))
        self._echo_hp_a = float(math.exp(-2.0 * math.pi * 180.0 / fs))
        self._echo_lp_zi = np.zeros((1, 2), dtype=np.float64)
        self._echo_hp_zi = np.zeros((1, 2), dtype=np.float64)

        # Hall Reverb: 4 stereo-spread combs + real 1-pole IIR damping + 2 series Schroeder all-pass diffusers
        comb_ms_l = [29.7, 37.1, 41.1, 43.7]
        self._comb_lens_l = [int(fs * ms / 1000.0) for ms in comb_ms_l]
        self._comb_lens_r = [l + 23 for l in self._comb_lens_l]  # Stereo spread
        self._comb_bufs_l = [np.zeros(l, dtype=np.float32) for l in self._comb_lens_l]
        self._comb_bufs_r = [np.zeros(l, dtype=np.float32) for l in self._comb_lens_r]
        self._comb_pos_l = [0] * 4
        self._comb_pos_r = [0] * 4
        self._comb_damp_zi_l = [np.zeros(1, dtype=np.float64) for _ in range(4)]
        self._comb_damp_zi_r = [np.zeros(1, dtype=np.float64) for _ in range(4)]

        # 2 Series All-Pass diffusers (scaled by sample rate; processed in causal sub-blocks!)
        sr_scale = fs / 44100.0
        ap_lens = [max(64, int(round(557 * sr_scale))), max(64, int(round(677 * sr_scale)))]
        self._ap_lens_l = list(ap_lens)
        self._ap_lens_r = [l + max(1, int(round(19 * sr_scale))) for l in ap_lens]
        self._ap_bufs_l = [np.zeros(l, dtype=np.float32) for l in self._ap_lens_l]
        self._ap_bufs_r = [np.zeros(l, dtype=np.float32) for l in self._ap_lens_r]
        self._ap_pos_l = [0, 0]
        self._ap_pos_r = [0, 0]

        # Jet Flanger ring buffer (35 ms) + quadrature stereo LFO
        self._flange_len = int(fs * 0.035)
        self._flange_buf = np.zeros((self._flange_len, 2), dtype=np.float32)
        self._flange_pos = 0
        self._lfo_phase = 0.0

        # Beat Gater phase
        self._gate_phase = 0.0

        # Bitcrusher continuous sample-and-hold state
        self._crush_phase = 0.0
        self._crush_hold = np.zeros(2, dtype=np.float32)

        # Smooth wet ramp & tail energy tracker
        self._smooth_wet = 0.0
        self._smooth_send = 0.0
        self._tail_energy = 0.0
        self._last_assign = (self.assign_a, self.assign_b)
        self._last_fx_type = self.fx_type

    def reset(self) -> None:
        self._delay_buf.fill(0.0)
        self._echo_lp_zi.fill(0.0)
        self._echo_hp_zi.fill(0.0)
        for b in self._comb_bufs_l + self._comb_bufs_r + self._ap_bufs_l + self._ap_bufs_r:
            b.fill(0.0)
        for z in self._comb_damp_zi_l + self._comb_damp_zi_r:
            z.fill(0.0)
        self._flange_buf.fill(0.0)
        self._lfo_phase = 0.0
        self._gate_phase = 0.0
        self._crush_phase = 0.0
        self._crush_hold.fill(0.0)
        self._tail_energy = 0.0
        self._smooth_wet = 0.0
        self._smooth_send = 0.0
        self._last_gate_env = 1.0

    def has_active_tail(self) -> bool:
        return self.enabled or self._smooth_wet > 1e-4 or self._tail_energy > 1e-4

    def process(
        self,
        block: np.ndarray,
        master_bpm: float = 124.0,
        master_beat_phase: float | None = None,
        cur_assign: tuple[bool, bool] | None = None,
    ) -> np.ndarray:
        """Process stereo audio block (N, 2) float32 with smooth enable/disable tail decay."""
        n = block.shape[0]
        if n == 0:
            return block.astype(np.float32, copy=False)

        # Snapshot mutable UI/AutoMix properties once to avoid torn reads mid-block!
        assign_snap = cur_assign if cur_assign is not None else (bool(self.assign_a), bool(self.assign_b))
        fx_name = str(self.fx_type)
        enabled = bool(self.enabled)
        dw_raw = float(self.dry_wet)
        dry_wet_val = float(np.clip(dw_raw, 0.0, 1.0)) if math.isfinite(dw_raw) else 0.0

        # Clear buffers if routing assignment or FX type changed (prevents stale tail bleed!)
        if assign_snap != self._last_assign or fx_name != self._last_fx_type:
            self.reset()
            self._last_assign = assign_snap
            self._last_fx_type = fx_name

        is_time_fx = fx_name in ("Echo Delay", "Hall Reverb")
        target_wet = dry_wet_val if enabled else 0.0
        target_send = 1.0 if enabled else 0.0

        # For time-based FX (Echo/Reverb), keep wet <= 0.5 while draining so dry stays full unity (0 dB, no pop!)
        if is_time_fx and not enabled and self._tail_energy > 1e-4:
            effective_target_wet = min(dry_wet_val, 0.50)
        else:
            effective_target_wet = target_wet

        if not (enabled or self._smooth_wet > 1e-4 or self._tail_energy > 1e-4):
            return block

        prev_wet = self._smooth_wet
        wet_ramp = np.linspace(prev_wet, effective_target_wet, n, dtype=np.float32)[:, None]
        send_ramp = np.linspace(self._smooth_send, target_send, n, dtype=np.float32)[:, None]
        self._smooth_wet = effective_target_wet
        self._smooth_send = target_send

        # For time-based FX, gate input send on disable so existing Echo/Reverb tails ring out cleanly!
        fx_input = (block * send_ramp) if is_time_fx else block

        if fx_name == "Echo Delay":
            wet_sig = self._process_echo(fx_input, master_bpm)
        elif fx_name == "Hall Reverb":
            wet_sig = self._process_reverb(fx_input)
        elif fx_name == "Beat Gater":
            wet_sig = self._process_gater(block, master_bpm, master_beat_phase)
        elif fx_name == "Jet Flanger":
            wet_sig = self._process_flanger(block, master_bpm)
        elif fx_name == "Bitcrusher":
            wet_sig = self._process_bitcrusher(block)
        else:
            wet_sig = block

        if is_time_fx:
            blk_peak = float(np.max(np.abs(wet_sig)))
            in_peak = float(np.max(np.abs(fx_input)))
            # Time-based tail energy decay (block-size invariant!)
            decay_factor = math.exp(-n / (0.75 * self.fs))
            self._tail_energy = max(blk_peak, in_peak, self._tail_energy * decay_factor)
            if not enabled and self._tail_energy < 2e-4:
                self._tail_energy = 0.0
                wet_ramp = np.linspace(prev_wet, 0.0, n, dtype=np.float32)[:, None]
                self._smooth_wet = 0.0
            # Traktor Send/Insert law: dry stays full up to 0.5, wet ramps 0..1 over 0..0.5,
            # then dry fades out 0.5..1.0 -> zero -3 dB mid-sweep dip!
            dry_g = np.clip(2.0 * (1.0 - wet_ramp), 0.0, 1.0)
            wet_g = np.clip(2.0 * wet_ramp, 0.0, 1.0)
            return (block * dry_g + wet_sig * wet_g).astype(np.float32)

        self._tail_energy = 0.0
        # Equal-power mix for insert FX (Gater, Flanger, Bitcrusher)
        angle = wet_ramp * (math.pi * 0.5)
        return (block * np.cos(angle) + wet_sig * np.sin(angle)).astype(np.float32)

    def _process_echo(self, block: np.ndarray, bpm: float) -> np.ndarray:
        """Tempo-synced bandpassed ping-pong stereo echo delay with click-free rate changes."""
        n = block.shape[0]
        bpm = max(60.0, min(200.0, float(bpm) if math.isfinite(bpm) else 124.0))
        beat_sec = 60.0 / bpm
        p1 = float(np.clip(self.param1, 0.0, 1.0))
        idx = min(len(ECHO_DIVISIONS) - 1, int(p1 * len(ECHO_DIVISIONS)))
        delay_samples = int(max(n + 16, min(self._delay_len - n - 16, ECHO_DIVISIONS[idx] * beat_sec * self.fs)))
        feedback = 0.15 + 0.72 * float(np.clip(self.param2, 0.0, 1.0))

        # Crossfade cleanly if delay time changed (eliminates rate-knob clicks!)
        read_start = (self._delay_pos - delay_samples) % self._delay_len
        read_idx = (read_start + np.arange(n)) % self._delay_len
        delayed = self._delay_buf[read_idx].copy()

        if delay_samples != self._last_delay_samps and self._last_delay_samps >= n:
            old_start = (self._delay_pos - self._last_delay_samps) % self._delay_len
            old_idx = (old_start + np.arange(n)) % self._delay_len
            old_delayed = self._delay_buf[old_idx]
            xf = np.linspace(0.0, 1.0, n, dtype=np.float32)[:, None]
            delayed = old_delayed * (1.0 - xf) + delayed * xf
        self._last_delay_samps = delay_samples

        # Bandpass feedback (HPF ~180 Hz + LPF ~5.2 kHz) so sub-bass doesn't mud up!
        d64 = delayed.astype(np.float64)
        a_lp = self._echo_lp_a
        lp_out, self._echo_lp_zi = lfilter([1.0 - a_lp], [1.0, -a_lp], d64, axis=0, zi=self._echo_lp_zi)
        a_hp = self._echo_hp_a
        bp_out, self._echo_hp_zi = lfilter([a_hp, -a_hp], [1.0, -a_hp], lp_out, axis=0, zi=self._echo_hp_zi)
        bp = bp_out.astype(np.float32)

        # True stereo ping-pong: inject mono-summed input slightly left-biased, swap L<->R on feedback!
        to_write = np.empty_like(block)
        to_write[:, 0] = np.tanh(block[:, 0] * 0.90 + block[:, 1] * 0.10 + bp[:, 1] * feedback)
        to_write[:, 1] = np.tanh(block[:, 1] * 0.45 + bp[:, 0] * feedback)

        write_idx = (self._delay_pos + np.arange(n)) % self._delay_len
        self._delay_buf[write_idx] = to_write
        self._delay_pos = (self._delay_pos + n) % self._delay_len

        return delayed

    def _process_reverb(self, block: np.ndarray) -> np.ndarray:
        """Lush stereo Hall Reverb: 4 damped stereo-spread combs + 2 unity-gain Schroeder all-pass diffusers."""
        n = block.shape[0]
        decay = 0.50 + 0.42 * float(np.clip(self.param1, 0.0, 1.0))
        damp = 0.12 + 0.68 * float(np.clip(self.param2, 0.0, 1.0))
        b_lp = [1.0 - damp]
        a_lp = [1.0, -damp]

        # Causal sub-block cap guarantees chunk <= shortest delay line even when frames > 512
        max_sub = min(min(self._ap_lens_l), min(self._comb_lens_l))
        out = np.empty((n, 2), dtype=np.float32)
        g_ap = 0.5

        pos = 0
        while pos < n:
            k = min(max_sub, n - pos)
            seg = block[pos : pos + k]
            in_l = seg[:, 0] * 0.7 + seg[:, 1] * 0.3
            in_r = seg[:, 1] * 0.7 + seg[:, 0] * 0.3
            acc_l = np.zeros(k, dtype=np.float32)
            acc_r = np.zeros(k, dtype=np.float32)
            ar_k = np.arange(k)

            # 4 Parallel Damped Comb Filters (real stateful 1-pole IIR damping!)
            for i in range(4):
                bl = self._comb_lens_l[i]
                pl = self._comb_pos_l[i]
                idx_l = (pl + ar_k) % bl
                del_l = self._comb_bufs_l[i][idx_l].copy()
                dmp_l, self._comb_damp_zi_l[i] = lfilter(b_lp, a_lp, del_l.astype(np.float64), zi=self._comb_damp_zi_l[i])
                self._comb_bufs_l[i][idx_l] = np.tanh(in_l + dmp_l.astype(np.float32) * decay)
                self._comb_pos_l[i] = (pl + k) % bl
                acc_l += del_l

                br = self._comb_lens_r[i]
                pr = self._comb_pos_r[i]
                idx_r = (pr + ar_k) % br
                del_r = self._comb_bufs_r[i][idx_r].copy()
                dmp_r, self._comb_damp_zi_r[i] = lfilter(b_lp, a_lp, del_r.astype(np.float64), zi=self._comb_damp_zi_r[i])
                self._comb_bufs_r[i][idx_r] = np.tanh(in_r + dmp_r.astype(np.float32) * decay)
                self._comb_pos_r[i] = (pr + k) % br
                acc_r += del_r

            # 2 Series True Unity-Gain Schroeder All-Pass Diffusers: v = x + g*d, y = d - g*v
            sig_l = acc_l * 0.28
            sig_r = acc_r * 0.28
            for j in range(2):
                al = self._ap_lens_l[j]
                pl = self._ap_pos_l[j]
                idx_l = (pl + ar_k) % al
                buf_out_l = self._ap_bufs_l[j][idx_l].copy()
                v_l = sig_l + buf_out_l * g_ap
                self._ap_bufs_l[j][idx_l] = v_l
                sig_l = buf_out_l - v_l * g_ap
                self._ap_pos_l[j] = (pl + k) % al

                ar = self._ap_lens_r[j]
                pr = self._ap_pos_r[j]
                idx_r = (pr + ar_k) % ar
                buf_out_r = self._ap_bufs_r[j][idx_r].copy()
                v_r = sig_r + buf_out_r * g_ap
                self._ap_bufs_r[j][idx_r] = v_r
                sig_r = buf_out_r - v_r * g_ap
                self._ap_pos_r[j] = (pr + k) % ar

            out[pos : pos + k, 0] = sig_l
            out[pos : pos + k, 1] = sig_r
            pos += k

        return out

    def _process_gater(self, block: np.ndarray, bpm: float, master_beat_phase: float | None = None) -> np.ndarray:
        """Beatgrid-synced rhythmic trance gate with fixed 3 ms raised-cosine edges & block-boundary smoothing."""
        n = block.shape[0]
        bpm = max(30.0, min(300.0, float(bpm) if math.isfinite(bpm) else 124.0))
        rates = [1.0, 2.0, 4.0, 8.0]
        p1 = float(np.clip(self.param1, 0.0, 1.0))
        rate = rates[min(len(rates) - 1, int(p1 * len(rates)))]
        duty = 0.20 + 0.65 * float(np.clip(self.param2, 0.0, 1.0))

        cycles_per_sample = (bpm / 60.0) * rate / self.fs
        if master_beat_phase is not None:
            start_phase = (master_beat_phase * rate) % 1.0
        else:
            start_phase = self._gate_phase

        phases = (start_phase + np.arange(n, dtype=np.float64) * cycles_per_sample) % 1.0
        self._gate_phase = float((start_phase + n * cycles_per_sample) % 1.0)

        # Fixed ~3 ms de-click edge converted to phase fraction
        edge = min(duty * 0.4, max(0.005, 0.003 * self.fs * cycles_per_sample))
        env = np.where(phases < duty, 1.0, 0.0).astype(np.float32)
        rise_mask = phases < edge
        if np.any(rise_mask):
            env[rise_mask] = (0.5 - 0.5 * np.cos(math.pi * phases[rise_mask] / edge)).astype(np.float32)
        fall_mask = (phases >= duty - edge) & (phases < duty)
        if np.any(fall_mask):
            env[fall_mask] = (0.5 - 0.5 * np.cos(math.pi * (duty - phases[fall_mask]) / edge)).astype(np.float32)

        # Smooth any boundary jump (rate/duty knob change or deck jump) over ~2.5 ms
        prev_e = float(getattr(self, "_last_gate_env", 1.0))
        if n > 0 and abs(float(env[0]) - prev_e) > 0.08:
            sm = min(n, max(8, int(0.0025 * self.fs)))
            blend = np.linspace(0.0, 1.0, sm, dtype=np.float32)
            env[:sm] = prev_e * (1.0 - blend) + env[:sm] * blend
        if n > 0:
            self._last_gate_env = float(env[-1])

        return (block * env[:, None]).astype(np.float32)

    def _process_flanger(self, block: np.ndarray, bpm: float) -> np.ndarray:
        """Causal stereo DJ Jet Flanger processed in sub-blocks <= min_delay (zero stale-buffer glitches!)."""
        n = block.shape[0]
        bpm = max(30.0, min(300.0, float(bpm) if math.isfinite(bpm) else 124.0))
        # BPM-scaled LFO rate (from 1/16 beat up to 16-beat jet sweep)
        rate_hz = (bpm / 60.0) * (0.0625 + 1.5 * (float(np.clip(self.param1, 0.0, 1.0)) ** 1.8))
        feedback = 0.25 + 0.58 * float(np.clip(self.param2, 0.0, 1.0))

        out = np.empty_like(block)
        sub = max(1, min(16, int(0.0005 * self.fs) - 2))
        flen = self._flange_len
        ar_sub = np.arange(sub, dtype=np.float64)
        ar_sub_i = np.arange(sub, dtype=np.int64)

        pos = 0
        while pos < n:
            k = min(sub, n - pos)
            t = ar_sub[:k]
            ph_l = self._lfo_phase + t * rate_hz / self.fs
            ph_r = ph_l + 0.25  # 90-deg quadrature stereo LFO sweep!
            self._lfo_phase = float((self._lfo_phase + k * rate_hz / self.fs) % 1.0)

            lfo_l = 0.5 * (1.0 + np.sin(2.0 * math.pi * ph_l))
            lfo_r = 0.5 * (1.0 + np.sin(2.0 * math.pi * ph_r))
            del_l = (0.0005 + 0.0085 * lfo_l) * self.fs
            del_r = (0.0005 + 0.0085 * lfo_r) * self.fs

            w_idx = (self._flange_pos + ar_sub_i[:k]) % flen
            seg = block[pos : pos + k]

            # Read interpolated L and R delays causally
            r_l = (self._flange_pos + t - del_l) % flen
            i0_l = np.floor(r_l).astype(np.int64) % flen
            i1_l = (i0_l + 1) % flen
            f_l = (r_l - np.floor(r_l)).astype(np.float32)
            dl = self._flange_buf[i0_l, 0] * (1.0 - f_l) + self._flange_buf[i1_l, 0] * f_l

            r_r = (self._flange_pos + t - del_r) % flen
            i0_r = np.floor(r_r).astype(np.int64) % flen
            i1_r = (i0_r + 1) % flen
            f_r = (r_r - np.floor(r_r)).astype(np.float32)
            dr = self._flange_buf[i0_r, 1] * (1.0 - f_r) + self._flange_buf[i1_r, 1] * f_r

            self._flange_buf[w_idx, 0] = np.tanh(seg[:, 0] + dl * feedback)
            self._flange_buf[w_idx, 1] = np.tanh(seg[:, 1] + dr * feedback)
            self._flange_pos = (self._flange_pos + k) % flen

            out[pos : pos + k, 0] = (seg[:, 0] + dl) * 0.707
            out[pos : pos + k, 1] = (seg[:, 1] + dr) * 0.707
            pos += k

        return out

    def _process_bitcrusher(self, block: np.ndarray) -> np.ndarray:
        """Continuous-phase sample-rate decimation & bit-depth reduction (no 86 Hz block reset!)."""
        n = block.shape[0]
        # Smooth continuous step size 1.0 .. 24.0
        step = 1.0 + 23.0 * (float(np.clip(self.param1, 0.0, 1.0)) ** 1.6)
        bits = 16.0 - 13.0 * float(np.clip(self.param2, 0.0, 1.0))
        levels = max(4.0, 2.0 ** (bits - 1.0))

        # Vectorized continuous sample-and-hold across block boundaries (zero 86 Hz boundary stutter!)
        self._crush_phase = self._crush_phase % step
        prev_bucket = int(math.floor((self._crush_phase - 1.0) / step))
        ph = self._crush_phase + np.arange(n, dtype=np.float64)
        bucket = np.floor(ph / step).astype(np.int64)
        self._crush_phase = float((self._crush_phase + n) % step)

        changes = np.empty(n, dtype=bool)
        changes[0] = (bucket[0] != prev_bucket)
        changes[1:] = (bucket[1:] != bucket[:-1])

        decimated = np.empty_like(block)
        if not np.any(changes):
            decimated[:] = self._crush_hold
        else:
            # Propagate last-changed index forward via np.maximum.accumulate
            src_idx = np.where(changes, np.arange(n), -1)
            last_idx = np.maximum.accumulate(src_idx)
            held_mask = last_idx < 0
            if np.any(held_mask):
                decimated[held_mask] = self._crush_hold
            valid = ~held_mask
            decimated[valid] = block[last_idx[valid]]
            self._crush_hold = decimated[-1].copy()

        quantized = np.round(decimated * levels) / levels
        return quantized.astype(np.float32)
