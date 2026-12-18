"""Master DJ Mixer Engine: sounddevice real-time stream, true equal-power crossfader,
tail-draining FX bus, transparent stereo brickwall limiter, pre-limiter clip LED, and 24-bit WAV recorder."""

from __future__ import annotations

import ctypes
import datetime
import math
import os
import queue
import sys
import threading
from typing import List, Optional, Tuple
import numpy as np
import sounddevice as sd
import soundfile as sf

if sys.platform == "win32":
    from ctypes import wintypes

    _KERNEL32 = ctypes.WinDLL("kernel32", use_last_error=True)
    _KERNEL32.GetCurrentThread.restype = wintypes.HANDLE
    _KERNEL32.SetThreadPriority.argtypes = [wintypes.HANDLE, ctypes.c_int]
    _KERNEL32.SetThreadPriority.restype = wintypes.BOOL
else:
    _KERNEL32 = None

from ..models import BLOCK_SIZE, SAMPLE_RATE
from .audio_io import load_audio_stereo as load_audio_file_stereo
from .deck import DeckDSP
from .fx_units import FXUnit


class MasterRecorder:
    """Background 24-bit WAV writer with per-session queue/stop_event so recording never stalls or corrupts."""

    def __init__(self, fs: int = SAMPLE_RATE) -> None:
        self.fs = fs
        self._queue: Optional[queue.Queue[Optional[np.ndarray]]] = None
        self._stop_event: Optional[threading.Event] = None
        self._thread: Optional[threading.Thread] = None
        self._session_id: int = 0
        self.recording: bool = False
        self.output_path: str = ""
        self.frames_written: int = 0
        self.dropped_blocks: int = 0
        self.last_error: str = ""

    def start(self, output_dir: str, fs: Optional[int] = None) -> str:
        if self.recording or self._thread is not None:
            self.stop()
        if fs is not None:
            self.fs = int(fs)
        os.makedirs(output_dir, exist_ok=True)
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:18]
        out_path = os.path.join(output_dir, f"GenMix_{ts}.wav")
        suffix = 1
        while os.path.exists(out_path):
            out_path = os.path.join(output_dir, f"GenMix_{ts}_{suffix}.wav")
            suffix += 1

        # Open SoundFile synchronously so permission/path errors surface immediately!
        wav = sf.SoundFile(
            out_path,
            mode="w",
            samplerate=self.fs,
            channels=2,
            subtype="PCM_24",
        )

        self._session_id += 1
        sid = self._session_id
        self.output_path = out_path
        self.frames_written = 0
        self.dropped_blocks = 0
        self.last_error = ""

        session_q: queue.Queue[Optional[np.ndarray]] = queue.Queue(maxsize=256)
        stop_ev = threading.Event()
        self._queue = session_q
        self._stop_event = stop_ev
        self.recording = True
        self._thread = threading.Thread(
            target=self._writer_loop,
            args=(wav, sid, session_q, stop_ev),
            daemon=True,
        )
        self._thread.start()
        return self.output_path

    def push_block(self, block: np.ndarray) -> None:
        q = self._queue
        if not self.recording or q is None:
            return
        try:
            q.put_nowait(block.copy())
        except queue.Full:
            self.dropped_blocks += 1

    def stop(self) -> str:
        self.recording = False
        stop_ev = self._stop_event
        if stop_ev is not None:
            stop_ev.set()
        q = self._queue
        if q is not None:
            try:
                q.put_nowait(None)  # Wake writer immediately instead of waiting 100 ms timeout
            except queue.Full:
                pass
        thr = self._thread
        if thr is not None:
            thr.join(timeout=8.0)
            self._thread = None
        self._queue = None
        self._stop_event = None
        return self.output_path

    def _writer_loop(
        self,
        wav: sf.SoundFile,
        session_id: int,
        session_q: queue.Queue[Optional[np.ndarray]],
        stop_ev: threading.Event,
    ) -> None:
        try:
            with wav:
                while True:
                    try:
                        blk = session_q.get(timeout=0.1)
                    except queue.Empty:
                        if stop_ev.is_set():
                            break
                        continue
                    if blk is None:
                        if stop_ev.is_set() and session_q.empty():
                            break
                        continue
                    wav.write(np.clip(blk, -1.0, 1.0))
                    if session_id == self._session_id:
                        self.frames_written += blk.shape[0]
        except Exception as exc:
            if session_id == self._session_id:
                self.last_error = str(exc)
                self.recording = False


class TransparentBrickwallLimiter:
    """Stereo-linked envelope-following brickwall limiter (strictly linear below -1.5 dBFS)."""

    def __init__(self, fs: int = SAMPLE_RATE, ceiling: float = 0.966) -> None:
        self.fs = fs
        self.ceiling = ceiling  # -0.3 dBFS
        self._gain = 1.0
        self.gain_reduction_db: float = 0.0

    def process(self, block: np.ndarray) -> np.ndarray:
        if not np.all(np.isfinite(block)):
            block = np.nan_to_num(block, nan=0.0, posinf=1.0, neginf=-1.0)
        n = block.shape[0]
        if n == 0:
            return block.astype(np.float32, copy=False)

        blk_peak = float(np.max(np.abs(block)))
        target_gain = min(1.0, self.ceiling / blk_peak) if blk_peak > self.ceiling else 1.0
        rel_coeff = math.exp(-n / (0.080 * self.fs))

        # Fast ~0.5 ms attack, smooth ~80 ms club release scaled dynamically to block length `n`
        if target_gain < self._gain:
            next_gain = target_gain
            atk = min(n, max(1, int(0.0005 * self.fs)))
            if atk < n:
                ramp = np.empty(n, dtype=np.float32)
                ramp[:atk] = np.linspace(self._gain, next_gain, atk, dtype=np.float32)
                ramp[atk:] = next_gain
            else:
                ramp = np.linspace(self._gain, next_gain, n, dtype=np.float32)
            out = block * ramp[:, None]
        else:
            next_gain = target_gain + rel_coeff * (self._gain - target_gain)
            if abs(next_gain - self._gain) > 1e-4:
                ramp = np.linspace(self._gain, next_gain, n, dtype=np.float32)[:, None]
                out = block * ramp
            elif next_gain < 0.9999:
                out = block * next_gain
            else:
                out = block

        self._gain = next_gain
        self.gain_reduction_db = float(20.0 * math.log10(max(1e-4, next_gain)))

        # Strictly linear soft-knee safety ceiling ONLY above 0.92 (never distorts normal audio!)
        abs_out = np.abs(out)
        over = abs_out > 0.92
        if np.any(over):
            # Asymptotically maps [0.92, inf) -> [0.92, 0.988) without ever hard-clipping
            excess = abs_out[over] - 0.92
            soft = 0.92 + 0.068 * np.tanh(excess / 0.068)
            out = out.copy()
            out[over] = np.sign(out[over]) * soft

        return out.astype(np.float32, copy=False)


class MixerEngine:
    """Real-time 2-deck DJ Mixer Engine driven by PortAudio / sounddevice."""

    def __init__(self, fs: int = SAMPLE_RATE, block_size: int = BLOCK_SIZE) -> None:
        self.fs = fs
        self.block_size = block_size

        self.deck_a = DeckDSP("A", fs=fs)
        self.deck_b = DeckDSP("B", fs=fs)
        self.fx1 = FXUnit("FX1", fs=fs)
        self.fx2 = FXUnit("FX2", fs=fs)
        self.fx1.assign_a = True
        self.fx2.assign_b = True

        # Master Mixer State
        self.crossfader: float = 0.0          # -1.0 (Full A) .. 0.0 (Center) .. +1.0 (Full B)
        self.crossfader_curve: str = "constant_power"
        self.master_volume: float = 0.88      # 0.0 .. 1.2
        self.master_bpm: float = 124.0
        self.master_deck: str = "A"
        self.auto_master: bool = True         # Traktor-style automatic MST handoff on stop / fade-out

        # Smoothed crossfader & master volume gains
        self._smooth_ga: float = 0.707
        self._smooth_gb: float = 0.707
        self._smooth_master: float = 0.88

        # Transparent Brickwall Limiter
        self.limiter = TransparentBrickwallLimiter(fs=fs)

        # Master Peak VU Meters + Pre-Limiter Clip Detection
        self.master_peak_l: float = 0.0
        self.master_peak_r: float = 0.0
        self.master_pre_peak: float = 0.0
        self.master_clip_hold: int = 0  # frames remaining for clip LED

        # Diagnostics
        self.xrun_count: int = 0
        self.callback_error_count: int = 0
        self.last_callback_error: str = ""

        # Recorder
        self.recorder = MasterRecorder(fs=fs)

        # Output Stream (supports 2-ch Stereo Master OR 4-ch Master [1-2] + Headphone Cue PFL [3-4])
        self._stream: Optional[sd.OutputStream] = None
        self.device_index: Optional[int] = None
        self.output_channels: int = 2
        self.cue_volume: float = 0.85
        self._smooth_cue_vol: float = 0.85
        self._smooth_cue_pfl: float = 0.0
        self.stream_error: str = ""
        self.running: bool = False
        self._boosted_tid: int = 0

    def get_deck(self, deck_id: str) -> DeckDSP:
        return self.deck_a if deck_id.upper() == "A" else self.deck_b

    def get_other_deck(self, deck_id: str) -> DeckDSP:
        return self.deck_b if deck_id.upper() == "A" else self.deck_a

    # ------------------------------------------------------------------
    # Audio Device Management
    # ------------------------------------------------------------------
    @staticmethod
    def list_output_devices() -> List[Tuple[int, str]]:
        devices: List[Tuple[int, str]] = []
        try:
            devs = sd.query_devices()
            hostapis = sd.query_hostapis()
            for idx, d in enumerate(devs):
                if d.get("max_output_channels", 0) >= 2:
                    api_name = hostapis[d["hostapi"]]["name"] if d.get("hostapi") is not None else ""
                    devices.append((idx, f"{d['name']} ({api_name})"))
        except Exception:
            pass
        return devices

    def start(self, device: Optional[int] = None) -> bool:
        self.stop()
        self.device_index = device
        # Auto-enable 4-channel Master (1-2) + Headphone Cue PFL (3-4) on 4+ channel DJ interfaces (DDJ-FLX10, S4, etc.)
        channels = 2
        target_latency: float | str = "low"
        try:
            dev_info = sd.query_devices(device, "output") if device is not None else sd.query_devices(kind="output")
            if int(dev_info.get("max_output_channels", 2)) >= 4:
                channels = 4
            low_lat = float(dev_info.get("default_low_output_latency", 0.065))
            # Keep a >=65 ms safety floor (~6 audio blocks) so process launches/Defender scans never cause xrun clicks
            target_latency = max(0.065, low_lat)
        except Exception:
            channels = 2
            target_latency = "low"

        self._boosted_tid = 0
        for ch_try in ([4, 2] if channels == 4 else [2]):
            for lat_try in (target_latency, "low") if target_latency != "low" else ("low",):
                stream = None
                try:
                    stream = sd.OutputStream(
                        samplerate=self.fs,
                        blocksize=self.block_size,
                        channels=ch_try,
                        dtype="float32",
                        device=device,
                        latency=lat_try,
                        callback=self._audio_callback,
                    )
                    stream.start()
                    self._stream = stream
                    self.output_channels = ch_try
                    self.running = True
                    self.stream_error = ""
                    return True
                except Exception as exc:
                    self.stream_error = str(exc)
                    if stream is not None:
                        try:
                            stream.close()
                        except Exception:
                            pass
                    self._stream = None
        self.running = False
        return False

    def stop(self) -> None:
        if self.recorder.recording or self.recorder._thread is not None:
            self.recorder.stop()
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass
            self._stream = None
        self.running = False

    # ------------------------------------------------------------------
    # Master Clock, Beat-Sync & Continuous Phase-Lock
    # ------------------------------------------------------------------
    def set_master_deck(self, deck_id: str) -> None:
        deck_id = deck_id.upper()
        self.master_deck = deck_id
        self.deck_a.is_master = (deck_id == "A")
        self.deck_b.is_master = (deck_id == "B")
        d = self.get_deck(deck_id)
        d.sync_enabled = False
        d.phase_nudge = 0.0
        if d.is_loaded:
            self.master_bpm = d.effective_bpm

    def sync_deck(self, deck_id: str, align_phase: bool = True, align_bar: Optional[bool] = None) -> None:
        """Beat-sync `deck_id` to opposite deck atomically (with bar-1 lock when paused/cueing)."""
        deck = self.get_deck(deck_id)
        other = self.get_other_deck(deck_id)
        if other.is_loaded:
            # Transfer MASTER to opposite deck so SYNC never deadlocks on itself!
            self.set_master_deck(other.deck_id)
            # Lock A then B in strict canonical order so audio thread cannot advance Master mid-alignment!
            with self.deck_a._lock, self.deck_b._lock:
                target_bpm = other.effective_bpm
                deck.set_target_bpm(target_bpm)
                if align_phase and other.playing:
                    m_bpm = max(1.0, other.effective_bpm)
                    s_bpm = max(1.0, deck.effective_bpm)
                    ratio = s_bpm / m_bpm
                    use_bar = (not deck.playing) if align_bar is None else bool(align_bar)
                    if use_bar and 0.68 <= ratio <= 1.45:
                        deck._align_phase_unlocked(other.bar_beat_phase(), align_bar=True)
                    else:
                        m_ph = other.beat_phase()
                        tgt_ph = (m_ph * 2.0) % 1.0 if ratio > 1.45 else ((m_ph * 0.5) % 1.0 if ratio < 0.68 else m_ph)
                        deck._align_phase_unlocked(tgt_ph, align_bar=False)
                    # Re-apply target BPM at the newly aligned position (matters on elastic tracks!)
                    deck.set_target_bpm(target_bpm)
                self.master_bpm = target_bpm
                deck.phase_nudge = 0.0
                deck.sync_enabled = True
        else:
            deck.set_target_bpm(self.master_bpm)
            deck.sync_enabled = True

    def start_synced_deck(self, in_deck_id: str, out_deck_id: str, align_bar: bool = True) -> None:
        """Atomically align `in_deck` to `out_deck`'s exact audio-thread phase and start playback (0.0 ms slip!)."""
        in_deck = self.get_deck(in_deck_id)
        out_deck = self.get_deck(out_deck_id)
        with self.deck_a._lock, self.deck_b._lock:
            if not in_deck.is_loaded:
                return
            if out_deck.is_loaded:
                target_bpm = out_deck.effective_bpm
                in_deck.set_target_bpm(target_bpm)
                if out_deck.playing:
                    m_bpm = max(1.0, out_deck.effective_bpm)
                    s_bpm = max(1.0, in_deck.effective_bpm)
                    ratio = s_bpm / m_bpm
                    if align_bar and 0.68 <= ratio <= 1.45:
                        in_deck._align_phase_unlocked(out_deck.bar_beat_phase(), align_bar=True)
                    else:
                        m_ph = out_deck.beat_phase()
                        tgt_ph = (m_ph * 2.0) % 1.0 if ratio > 1.45 else ((m_ph * 0.5) % 1.0 if ratio < 0.68 else m_ph)
                        in_deck._align_phase_unlocked(tgt_ph, align_bar=False)
                    in_deck.set_target_bpm(target_bpm)
                self.master_bpm = target_bpm
            in_deck.phase_nudge = 0.0
            in_deck.sync_enabled = True
            in_deck._cue_holding = False
            if in_deck.position >= in_deck._total_samples - 2:
                in_deck.position = 0.0
            in_deck.playing = True

    def phase_offset(self) -> float:
        """Signed beat-phase difference between Deck B and Deck A in [-0.5, +0.5] (octave-aware)."""
        if not (self.deck_a.is_loaded and self.deck_b.is_loaded):
            return 0.0
        bpm_a = max(1.0, self.deck_a.effective_bpm)
        bpm_b = max(1.0, self.deck_b.effective_bpm)
        ratio = bpm_b / bpm_a
        ph_a = self.deck_a.beat_phase()
        ph_b = self.deck_b.beat_phase()
        if ratio > 1.45:
            diff = ph_b - ((ph_a * 2.0) % 1.0)
        elif ratio < 0.68:
            diff = ((ph_b * 2.0) % 1.0) - ph_a
        else:
            diff = ph_b - ph_a
        if diff > 0.5:
            diff -= 1.0
        elif diff < -0.5:
            diff += 1.0
        return diff

    def _update_sync_clock(self) -> None:
        """Auto-swap MST to the audible playing deck when current MST stops or is mixed out,
        then track master_bpm & maintain continuous BPM + gentle phase-lock on synced slave deck."""
        is_a_master = (self.master_deck == "A")
        master = self.deck_a if is_a_master else self.deck_b
        slave = self.deck_b if is_a_master else self.deck_a

        if self.auto_master and slave.is_loaded and slave.playing:
            if not (master.is_loaded and master.playing):
                # Current MST stopped/paused/unloaded while other deck is playing -> hand off MST!
                self.set_master_deck(slave.deck_id)
                master, slave = slave, master
            else:
                # Both playing: if current MST is mixed out (fader or crossfader at ~0) and other is audible -> hand off MST!
                ga, gb = self.crossfader_gains()
                lvl_m = master.fader * (ga if master.deck_id == "A" else gb)
                lvl_s = slave.fader * (ga if slave.deck_id == "A" else gb)
                if lvl_m < 0.03 and lvl_s >= 0.20:
                    self.set_master_deck(slave.deck_id)
                    master, slave = slave, master

        if master.is_loaded:
            self.master_bpm = master.effective_bpm
            if slave.sync_enabled and slave.is_loaded:
                slave.set_target_bpm(self.master_bpm)
                if master.playing and slave.playing:
                    # Gentle proportional phase-lock nudge (±0.8% max), accounting for 2x / 0.5x octave sync!
                    m_bpm = max(1.0, master.effective_bpm)
                    s_bpm = max(1.0, slave.effective_bpm)
                    ratio = s_bpm / m_bpm
                    m_ph = master.beat_phase()
                    s_ph = slave.beat_phase()
                    if ratio > 1.45:
                        err = ((m_ph * 2.0) % 1.0) - s_ph
                    elif ratio < 0.68:
                        err = m_ph - ((s_ph * 2.0) % 1.0)
                    else:
                        err = m_ph - s_ph
                    if err > 0.5:
                        err -= 1.0
                    elif err < -0.5:
                        err += 1.0
                    # Tight, pitch-transparent proportional phase-lock (±3.5% max, ~1-bar lock, <0.8 ms deadband)
                    if abs(err) < 0.0015:
                        slave.phase_nudge = 0.0
                    else:
                        slave.phase_nudge = float(np.clip(err * 0.38, -0.035, 0.035))
                else:
                    slave.phase_nudge = 0.0
            else:
                slave.phase_nudge = 0.0
        master.phase_nudge = 0.0

    # ------------------------------------------------------------------
    # True Equal-Power Crossfader Curves (no *1.15 clipping or deadzones!)
    # ------------------------------------------------------------------
    def crossfader_gains(self) -> Tuple[float, float]:
        raw_x = float(self.crossfader)
        x = float(np.clip(raw_x, -1.0, 1.0)) if math.isfinite(raw_x) else 0.0
        t = (x + 1.0) * 0.5  # 0.0 (Full A) .. 0.5 (Center) .. 1.0 (Full B)

        if self.crossfader_curve == "sharp_cut":
            g_a = 1.0 if t <= 0.88 else max(0.0, (1.0 - t) / 0.12)
            g_b = 1.0 if t >= 0.12 else max(0.0, t / 0.12)
            return g_a, g_b
        elif self.crossfader_curve == "smooth_linear":
            g_a = min(1.0, 2.0 * (1.0 - t))
            g_b = min(1.0, 2.0 * t)
            return g_a, g_b
        else:
            # True Equal-Power sine/cosine law: smooth across full travel, -3 dB center sum = 0 dB RMS
            return math.cos(t * math.pi * 0.5), math.sin(t * math.pi * 0.5)

    # ------------------------------------------------------------------
    # Real-Time Audio Block Mixing
    # ------------------------------------------------------------------
    def mix_block(self, frames: int) -> np.ndarray:
        if frames <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        self._update_sync_clock()

        # Capture start-of-block master beat phase BEFORE advancing deck playheads (only while playing!)
        master = self.deck_a if (self.master_deck == "A") else self.deck_b
        m_phase = master.beat_phase() if (master.is_loaded and master.playing) else None

        sig_a = self.deck_a.render_block(frames)
        sig_b = self.deck_b.render_block(frames)

        # Pre-crossfader FX for insert effects (Gater, Flanger, Bitcrusher),
        # and post-crossfader send-preserving tails for Echo/Reverb so Echo Out rings naturally!
        ga_tgt, gb_tgt = self.crossfader_gains()
        if abs(ga_tgt - self._smooth_ga) > 1e-4:
            ga_r = np.linspace(self._smooth_ga, ga_tgt, frames, dtype=np.float32)[:, None]
            self._smooth_ga = ga_tgt
        else:
            ga_r = ga_tgt
        if abs(gb_tgt - self._smooth_gb) > 1e-4:
            gb_r = np.linspace(self._smooth_gb, gb_tgt, frames, dtype=np.float32)[:, None]
            self._smooth_gb = gb_tgt
        else:
            gb_r = gb_tgt

        # Apply crossfader first so time-based FX (Echo/Reverb) receive faded deck and ring out post-fader!
        xf_a = sig_a * ga_r
        xf_b = sig_b * gb_r

        # Snapshot each FX routing once per block so mid-block GUI toggles never double-process an FX unit!
        fx_snaps = [(fx, (bool(fx.assign_a), bool(fx.assign_b))) for fx in (self.fx1, self.fx2)]

        # Clear stale tails on FX units unassigned from both decks
        for fx, (aa, ab) in fx_snaps:
            if not aa and not ab and fx.has_active_tail():
                fx.reset()

        # Run single-deck FX units whenever active OR draining an active Echo/Reverb tail!
        for fx, (aa, ab) in fx_snaps:
            if not fx.has_active_tail():
                continue
            if aa and not ab:
                xf_a = fx.process(xf_a, self.master_bpm, m_phase, cur_assign=(aa, ab))
            elif ab and not aa:
                xf_b = fx.process(xf_b, self.master_bpm, m_phase, cur_assign=(aa, ab))

        mixed = xf_a + xf_b

        # Master-bus FX when assigned to BOTH decks
        for fx, (aa, ab) in fx_snaps:
            if fx.has_active_tail() and aa and ab:
                mixed = fx.process(mixed, self.master_bpm, m_phase, cur_assign=(aa, ab))

        # Smoothed Master Volume (NaN-safe!)
        mv_raw = float(self.master_volume)
        mv_tgt = float(np.clip(mv_raw, 0.0, 1.25)) if math.isfinite(mv_raw) else 0.88
        if abs(mv_tgt - self._smooth_master) > 1e-4:
            mv_r = np.linspace(self._smooth_master, mv_tgt, frames, dtype=np.float32)[:, None]
            mixed *= mv_r
            self._smooth_master = mv_tgt
        elif abs(mv_tgt - 1.0) > 1e-4:
            mixed *= mv_tgt

        # Pre-limiter peak & clip indicator (shows real saturation BEFORE brickwall limiting!)
        pre_peak = float(np.max(np.abs(mixed)))
        self.master_pre_peak = max(self.master_pre_peak * 0.80, pre_peak)
        if pre_peak >= 0.98:
            self.master_clip_hold = 45  # ~0.5 sec clip LED latch
        elif self.master_clip_hold > 0:
            self.master_clip_hold -= 1

        # Transparent Stereo Brickwall Limiter
        mixed = self.limiter.process(mixed)

        # Update Master Peak VU (use pre-limiter level scaled so hitting red accurately reflects drive)
        self.master_peak_l = max(self.master_peak_l * 0.80, float(np.max(np.abs(mixed[:, 0]))))
        self.master_peak_r = max(self.master_peak_r * 0.80, float(np.max(np.abs(mixed[:, 1]))))

        if self.recorder.recording:
            self.recorder.push_block(mixed)

        return mixed

    def mix_cue_block(self, frames: int, master_block: np.ndarray) -> np.ndarray:
        """Render stereo Headphone Cue (PFL) bus for channels 3-4 of DJ audio interfaces (race- & click-free!)."""
        if frames <= 0:
            return np.zeros((0, 2), dtype=np.float32)
        # Snapshot last_pfl_block references locally to prevent TOCTOU TypeError if load_audio() resets them!
        pfl_a = self.deck_a.last_pfl_block
        pfl_b = self.deck_b.last_pfl_block
        has_a = bool(self.deck_a.pfl_enabled) and (pfl_a is not None) and (pfl_a.shape[0] == frames)
        has_b = bool(self.deck_b.pfl_enabled) and (pfl_b is not None) and (pfl_b.shape[0] == frames)
        any_pfl = bool(self.deck_a.pfl_enabled or self.deck_b.pfl_enabled)

        pfl_sig = np.zeros((frames, 2), dtype=np.float32)
        if has_a:
            pfl_sig += pfl_a
        if has_b:
            pfl_sig += pfl_b
        mst_sig = master_block * 0.75

        # Smooth PFL <-> Master cue crossfade (eliminates headphone clicks when toggling PFL!)
        tgt_pfl = 1.0 if any_pfl else 0.0
        if abs(tgt_pfl - self._smooth_cue_pfl) > 1e-4:
            p_r = np.linspace(self._smooth_cue_pfl, tgt_pfl, frames, dtype=np.float32)[:, None]
            self._smooth_cue_pfl = tgt_pfl
            cue = mst_sig * (1.0 - p_r) + pfl_sig * p_r
        else:
            cue = pfl_sig if any_pfl else mst_sig

        # Smooth headphone cue volume (zero zipper noise!)
        cv_raw = float(self.cue_volume)
        cv_tgt = float(np.clip(cv_raw, 0.0, 1.5)) if math.isfinite(cv_raw) else 0.85
        if abs(cv_tgt - self._smooth_cue_vol) > 1e-4:
            c_r = np.linspace(self._smooth_cue_vol, cv_tgt, frames, dtype=np.float32)[:, None]
            self._smooth_cue_vol = cv_tgt
            cue = cue * c_r
        else:
            cue = cue * cv_tgt

        if not np.all(np.isfinite(cue)):
            cue = np.nan_to_num(cue, nan=0.0, posinf=0.98, neginf=-0.98)
        # Soft saturation ceiling instead of harsh hard-clip when cueing 2 full-scale decks simultaneously
        return (0.98 * np.tanh(cue / 0.98)).astype(np.float32)

    def _boost_audio_thread_priority(self, tid: int) -> None:
        """Raise the PortAudio callback thread priority on Windows so background tasks never starve audio."""
        self._boosted_tid = tid
        if _KERNEL32 is None:
            return
        try:
            # THREAD_PRIORITY_HIGHEST = 2 (no admin required; preempts normal & below-normal workers)
            _KERNEL32.SetThreadPriority(_KERNEL32.GetCurrentThread(), 2)
        except Exception:
            pass

    def _audio_callback(self, outdata: np.ndarray, frames: int, time_info, status) -> None:
        tid = threading.get_ident()
        if tid != self._boosted_tid:
            self._boost_audio_thread_priority(tid)
        if status:
            self.xrun_count += 1
        try:
            master = self.mix_block(frames)
            if outdata.shape[1] >= 4:
                outdata[:, 0:2] = master
                outdata[:, 2:4] = self.mix_cue_block(frames, master)
            else:
                outdata[:, 0:2] = master
        except Exception as exc:
            self.callback_error_count += 1
            self.last_callback_error = str(exc)
            outdata.fill(0.0)
