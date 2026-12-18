"""GenMix Pro v1.0.0 — Launch Entry Point (Source & Frozen Windows .exe)."""

from __future__ import annotations

import ctypes
import os
import sys
import tempfile

# Ensure project root is importable when running from source
if not getattr(sys, "frozen", False):
    ROOT = os.path.dirname(os.path.abspath(__file__))
    if ROOT not in sys.path:
        sys.path.insert(0, ROOT)
else:
    # Point Numba's JIT cache to writable %LOCALAPPDATA% (never set NUMBA_DISABLE_JIT=1:
    # librosa's @guvectorize kernels crash with "'function' object has no attribute 'get_call_template'" when JIT is disabled!)
    if not os.environ.get("NUMBA_CACHE_DIR"):
        _local_base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        _candidates = [
            os.path.join(_local_base, "GenMix Pro", ".numba_cache"),
            os.path.join(tempfile.gettempdir(), "GenMixPro_numba_cache"),
        ]
        for _numba_cache in _candidates:
            try:
                os.makedirs(_numba_cache, exist_ok=True)
                os.environ["NUMBA_CACHE_DIR"] = _numba_cache
                break
            except OSError:
                continue

# Use native OS TLS root certificates (Windows Cert Store) for HTTPS requests
try:
    import truststore

    truststore.inject_into_ssl()
except Exception:
    pass

# Lightweight headless worker mode for isolated YuE2-3B generation (zero PyQt/GIL impact on live audio)
if "--yue2-worker" in sys.argv:
    _w_idx = sys.argv.index("--yue2-worker")
    _job_path = sys.argv[_w_idx + 1] if _w_idx + 1 < len(sys.argv) else ""
    from src.audio.yue2_generator import run_yue2_worker_cli

    raise SystemExit(run_yue2_worker_cli(_job_path))

_SMOKE_MODE = "--smoke-test" in sys.argv
if _SMOKE_MODE:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from src.paths import APP_NAME, APP_VERSION, get_bundle_dir
from PyQt6.QtGui import QIcon
from PyQt6.QtWidgets import QApplication
from src.ui.main_window import MinimalMixWindow
from src.ui.theme import DARK_QSS


def main() -> int:
    # Register versionless Windows AppUserModelID & elevate main DJ process priority above background workers
    if sys.platform == "win32":
        from ctypes import wintypes

        try:
            shell32 = ctypes.WinDLL("shell32")
            shell32.SetCurrentProcessExplicitAppUserModelID.argtypes = [wintypes.LPCWSTR]
            shell32.SetCurrentProcessExplicitAppUserModelID.restype = ctypes.c_long
            shell32.SetCurrentProcessExplicitAppUserModelID("GenMix.GenMixPro")
        except Exception:
            pass
        try:
            k32 = ctypes.WinDLL("kernel32")
            k32.GetCurrentProcess.argtypes = []
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            k32.SetPriorityClass.restype = wintypes.BOOL
            k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00008000)  # ABOVE_NORMAL_PRIORITY_CLASS
        except Exception:
            pass

    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setApplicationVersion(APP_VERSION)
    app.setStyleSheet(DARK_QSS)

    ico_path = os.path.join(get_bundle_dir(), "assets", "genmix_pro.ico")
    if os.path.isfile(ico_path):
        app.setWindowIcon(QIcon(ico_path))

    # Support isolated headless smoke-test flag for verifying frozen .exe builds cleanly without touching user settings
    smoke = _SMOKE_MODE or ("--smoke-test" in sys.argv)
    win = MinimalMixWindow(start_audio=not smoke, ephemeral=smoke)
    if os.path.isfile(ico_path):
        win.setWindowIcon(QIcon(ico_path))

    if smoke:
        # Also verify TrackAnalyzer (librosa + numba + RGB waveform + Musical Landscape) works inside frozen .exe!
        import math
        import tempfile
        import numpy as np
        import soundfile as sf
        from src.analysis.analyzer import TrackAnalyzer

        with tempfile.TemporaryDirectory() as _stmp:
            _wav = os.path.join(_stmp, "smoke_124bpm.wav")
            _sr = 44100
            _t = np.arange(_sr * 10, dtype=np.float32) / _sr
            _beat = (_t * (124.0 / 60.0)) % 1.0
            _sig = (
                np.sin(2.0 * math.pi * 60.0 * _t) * np.exp(-_beat * 12.0) * 0.7
                + np.sin(2.0 * math.pi * 440.0 * _t) * 0.15
            ).astype(np.float32)
            sf.write(_wav, np.stack([_sig, _sig], axis=1), _sr)
            _an = TrackAnalyzer(cache_dir=os.path.join(_stmp, "cache")).analyze(_wav, use_cache=False)
            assert _an.bpm > 40.0, f"Invalid BPM: {_an.bpm}"
            assert _an.overview_rgb is not None and len(_an.overview_rgb) > 100, "Missing overview_rgb"
            assert _an.hires_rgb is not None and len(_an.hires_rgb) > 100, "Missing hires_rgb"
            assert len(_an.sections) > 0, "Missing musical landscape sections"
        win.show()
        app.processEvents()
        win.close()
        return 0

    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
