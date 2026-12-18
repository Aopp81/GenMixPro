"""Universal audio file decoder supporting WAV, MP3, M4A/AAC, FLAC, OGG, OPUS, AIFF, WMA.

Uses fast native `soundfile` (libsndfile) for WAV/MP3/FLAC/OGG/AIFF and transparently
falls back to `ffmpeg` (stdin/stdout float32 stereo pipe) for M4A/AAC/ALAC/OPUS/MP4/WMA.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from typing import Optional
import numpy as np
import soundfile as sf
import soxr

from ..models import SAMPLE_RATE, SUPPORTED_AUDIO_EXTS
from ..paths import get_bundle_dir


def is_supported_audio(path: str) -> bool:
    return path.lower().endswith(SUPPORTED_AUDIO_EXTS)


def find_ffmpeg() -> Optional[str]:
    """Locate ffmpeg executable in bundle, on PATH, or common user install locations."""
    bundled = os.path.join(get_bundle_dir(), "bin", "ffmpeg.exe")
    if os.path.isfile(bundled):
        return bundled
    found = shutil.which("ffmpeg")
    if found:
        return found
    for cand in (
        os.path.expanduser(r"~\.local\bin\ffmpeg.exe"),
        r"C:\ffmpeg\bin\ffmpeg.exe",
        r"C:\Program Files\ffmpeg\bin\ffmpeg.exe",
    ):
        if os.path.isfile(cand):
            return cand
    return None


def _subprocess_flags() -> int:
    if sys.platform == "win32":
        return getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    return 0


def _decode_via_ffmpeg(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Decode any audio container (M4A, AAC, ALAC, OPUS, WMA, MP3, MP4) via ffmpeg pipe."""
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError(
            f"Cannot decode '{os.path.basename(path)}': install ffmpeg to support M4A/AAC/OPUS/WMA formats."
        )
    cmd = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        path,
        "-vn",
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "2",
        "-ar",
        str(int(target_sr)),
        "pipe:1",
    ]
    proc = subprocess.run(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        creationflags=_subprocess_flags(),
        timeout=90,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg decode failed for '{os.path.basename(path)}': {err or 'empty output'}")

    n_frames = len(proc.stdout) // 8
    if n_frames == 0:
        raise RuntimeError(f"Decoded zero audio frames from '{os.path.basename(path)}'")
    raw = np.frombuffer(proc.stdout, dtype="<f4", count=n_frames * 2)
    stereo = raw.reshape(n_frames, 2).copy()
    if not np.all(np.isfinite(stereo)):
        stereo = np.nan_to_num(stereo, nan=0.0, posinf=1.0, neginf=-1.0)
    return np.ascontiguousarray(stereo, dtype=np.float32)


def _downmix_to_stereo(data: np.ndarray) -> np.ndarray:
    """Fold mono or multichannel (>2ch) audio cleanly down to stereo without losing center/rear channels."""
    ch = data.shape[1]
    if ch == 1:
        return np.repeat(data, 2, axis=1)
    if ch == 2:
        return data
    if ch == 3:
        # L, R, C
        l = data[:, 0] + 0.7071 * data[:, 2]
        r = data[:, 1] + 0.7071 * data[:, 2]
    elif ch == 4:
        # L, R, Ls, Rs (quad)
        l = data[:, 0] + 0.7071 * data[:, 2]
        r = data[:, 1] + 0.7071 * data[:, 3]
    elif ch == 5:
        # L, R, C, Ls, Rs
        l = data[:, 0] + 0.7071 * data[:, 2] + 0.7071 * data[:, 3]
        r = data[:, 1] + 0.7071 * data[:, 2] + 0.7071 * data[:, 4]
    elif ch >= 8:
        # SMPTE 7.1: L, R, C, LFE, Ls, Rs, Lb, Rb
        l = data[:, 0] + 0.7071 * data[:, 2] + 0.5 * data[:, 3] + 0.7071 * data[:, 4] + 0.7071 * data[:, 6]
        r = data[:, 1] + 0.7071 * data[:, 2] + 0.5 * data[:, 3] + 0.7071 * data[:, 5] + 0.7071 * data[:, 7]
    else:
        # Standard SMPTE 5.1 (6-7ch): L, R, C, LFE, Ls, Rs
        l = data[:, 0] + 0.7071 * data[:, 2] + 0.5 * data[:, 3] + 0.7071 * data[:, 4]
        r = data[:, 1] + 0.7071 * data[:, 2] + 0.5 * data[:, 3] + 0.7071 * data[:, 5]
    out = np.stack([l, r], axis=1)
    peak = float(np.max(np.abs(out)))
    if peak > 1.0:
        out = out / peak
    return out.astype(np.float32)


def load_audio_stereo(path: str, target_sr: int = SAMPLE_RATE) -> np.ndarray:
    """Load any supported audio file (WAV/MP3/M4A/AAC/FLAC/OGG/OPUS/AIFF/WMA) to float32 stereo (N, 2)."""
    ext = os.path.splitext(path)[1].lower()
    # Native libsndfile path (WAV, MP3, FLAC, OGG, AIFF) — fast C-speed!
    if ext in (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"):
        try:
            data, sr = sf.read(path, dtype="float32", always_2d=True)
        except Exception:
            data = None
            sr = 0
        if data is not None:
            if data.shape[0] == 0:
                raise RuntimeError(f"Audio file contains zero frames: '{os.path.basename(path)}'")
            if not np.all(np.isfinite(data)):
                data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
            data = _downmix_to_stereo(data)
            if sr != target_sr:
                data = soxr.resample(data, sr, target_sr, quality="HQ").astype(np.float32)
                if not np.all(np.isfinite(data)):
                    data = np.nan_to_num(data, nan=0.0, posinf=1.0, neginf=-1.0)
            return np.ascontiguousarray(data, dtype=np.float32)

    return _decode_via_ffmpeg(path, target_sr=target_sr)


def probe_audio_readable(path: str) -> bool:
    """Quickly verify a newly downloaded/exported audio file is complete and readable."""
    ext = os.path.splitext(path)[1].lower()
    if ext in (".wav", ".mp3", ".flac", ".ogg", ".aiff", ".aif"):
        try:
            with sf.SoundFile(path, mode="r") as f:
                if f.frames > 0:
                    blk = f.read(frames=min(256, f.frames), dtype="float32")
                    if len(blk) > 0:
                        return True
        except Exception:
            pass
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        return False
    try:
        proc = subprocess.run(
            [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-i", path, "-t", "0.1", "-f", "null", "-"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            creationflags=_subprocess_flags(),
            timeout=10,
        )
        return proc.returncode == 0
    except Exception:
        return False
