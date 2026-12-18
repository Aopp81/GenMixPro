"""GenMix Pro MainWindow — Async Deck Loader, File-Stability Recursive Watcher,
Monotonic Auto-Mix Tick, Persistent QSettings & Hot Cues, Audio Error Banner, and Shortcuts."""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from typing import Dict, List, Optional, Tuple

from PyQt6.QtCore import QByteArray, QFileSystemWatcher, QObject, QRunnable, QSettings, QThread, QThreadPool, QTimer, Qt, pyqtSignal
from PyQt6.QtGui import QKeySequence, QShortcut
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from ..ai.automix_engine import AutoMixEngine
from ..ai.camelot import order_tracks_for_set
from ..ai.copilot import AIProviderConfig, DJCopilot, DJCopilotResponse, resolve_plan_to_queue
from ..analysis.analyzer import TrackAnalyzer, compute_rgb_waveform
from ..audio.audio_io import is_supported_audio, probe_audio_readable
from ..audio.demo_generator import generate_wav_tracks
from ..audio.mixer_engine import MixerEngine, load_audio_file_stereo
from ..audio.yue2_generator import YUE2_IPC_PREFIX, YuE2CancelledError
from ..midi.midi_controller import MidiControllerManager
from ..models import AutoMixItem, CuePoint, SAMPLE_RATE, TrackAnalysis, TrackInfo
from ..paths import APP_VERSION, get_bundle_dir, get_documents_dir, get_user_data_dir, is_frozen
from .ai_panel import AIPanel
from .deck_panel import DeckPanel
from .library_panel import GenerateWavsDialog, LibraryPanel
from .midi_dialog import MidiManagerDialog
from .mixer_panel import MixerPanel
from .store_panel import StorePanel


def _norm_path(p: str) -> str:
    return os.path.normcase(os.path.abspath(p))


def _assign_kill_on_close_job(proc: subprocess.Popen) -> Optional[int]:
    """Attach child subprocess to a Windows Job Object so it dies automatically if parent crashes."""
    if sys.platform != "win32":
        return None
    try:
        import ctypes
        from ctypes import wintypes

        class _IO_COUNTERS(ctypes.Structure):
            _fields_ = [(f, ctypes.c_uint64) for f in ("ReadOperationCount", "WriteOperationCount", "OtherOperationCount", "ReadTransferCount", "WriteTransferCount", "OtherTransferCount")]

        class _JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("PerProcessUserTimeLimit", ctypes.c_int64),
                ("PerJobUserTimeLimit", ctypes.c_int64),
                ("LimitFlags", wintypes.DWORD),
                ("MinimumWorkingSetSize", ctypes.c_size_t),
                ("MaximumWorkingSetSize", ctypes.c_size_t),
                ("ActiveProcessLimit", wintypes.DWORD),
                ("Affinity", ctypes.c_size_t),
                ("PriorityClass", wintypes.DWORD),
                ("SchedulingClass", wintypes.DWORD),
            ]

        class _JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
            _fields_ = [
                ("BasicLimitInformation", _JOBOBJECT_BASIC_LIMIT_INFORMATION),
                ("IoInfo", _IO_COUNTERS),
                ("ProcessMemoryLimit", ctypes.c_size_t),
                ("JobMemoryLimit", ctypes.c_size_t),
                ("PeakProcessMemoryUsed", ctypes.c_size_t),
                ("PeakJobMemoryUsed", ctypes.c_size_t),
            ]

        k32 = ctypes.WinDLL("kernel32")
        k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.SetInformationJobObject.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
        k32.SetInformationJobObject.restype = wintypes.BOOL
        k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
        k32.AssignProcessToJobObject.restype = wintypes.BOOL
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return None
        info = _JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = 0x00002000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(job)
            return None
        proc_handle = getattr(proc, "_handle", None)
        if not proc_handle or not k32.AssignProcessToJobObject(job, wintypes.HANDLE(int(proc_handle))):
            k32.CloseHandle(job)
            return None
        return int(job)
    except Exception:
        return None


def _close_win_handle(handle: Optional[int]) -> None:
    if handle is None or sys.platform != "win32":
        return
    try:
        import ctypes
        from ctypes import wintypes

        k32 = ctypes.WinDLL("kernel32")
        k32.CloseHandle.argtypes = [wintypes.HANDLE]
        k32.CloseHandle.restype = wintypes.BOOL
        k32.CloseHandle(wintypes.HANDLE(handle))
    except Exception:
        pass


class _DeckLoadSignals(QObject):
    loaded = pyqtSignal(str, str, object, object, int)  # (deck_id, norm_path, ndarray, preview_wf, request_id)
    failed = pyqtSignal(str, str, str, int)             # (deck_id, path, error, request_id)


def _build_instant_preview_waveform(audio) -> Optional[Tuple]:
    """Compute a fast (~20 ms) 22.05 kHz RGB waveform preview from already-decoded deck audio."""
    try:
        if audio is None or len(audio) < 128:
            return None
        y_mono = (0.5 * (audio[::2, 0] + audio[::2, 1])).astype("float32", copy=False)
        return compute_rgb_waveform(y_mono, SAMPLE_RATE // 2)
    except Exception:
        return None


class _DeckLoadRunnable(QRunnable):
    """Background worker that decodes & resamples audio files without blocking GUI or PortAudio."""

    def __init__(self, deck_id: str, path: str, request_id: int, need_preview_wf: bool = False) -> None:
        super().__init__()
        self.deck_id = deck_id.upper()
        self.path = path
        self.request_id = request_id
        self.need_preview_wf = need_preview_wf
        self.signals = _DeckLoadSignals()

    def run(self) -> None:
        try:
            audio = load_audio_file_stereo(self.path)
            preview_wf = _build_instant_preview_waveform(audio) if self.need_preview_wf else None
            self.signals.loaded.emit(self.deck_id, _norm_path(self.path), audio, preview_wf, self.request_id)
        except Exception as exc:
            self.signals.failed.emit(self.deck_id, self.path, str(exc), self.request_id)


class _WatchScanSignals(QObject):
    scanDone = pyqtSignal(list, list, dict, list)  # (ready_files, missing_keys, updated_pending, discovered_dirs)


class _WatchScanRunnable(QRunnable):
    """Offloads recursive Auto-Watch folder scanning & audio probing off the GUI thread."""

    def __init__(
        self,
        folders: List[str],
        lib_sigs: Dict[str, Tuple[str, int, float]],
        pending: Dict[str, Tuple[int, int, int, int]],  # (size, mtime_ns, polls, fail_count)
        immediate: bool = False,
    ) -> None:
        super().__init__()
        self.folders = list(folders)
        self.lib_sigs = lib_sigs
        self.pending = dict(pending)
        self.immediate = immediate
        self.signals = _WatchScanSignals()

    def run(self) -> None:
        ready_files: List[str] = []
        missing: List[str] = []
        discovered_dirs: List[str] = []
        try:
            missing = [k for k, (path, _sz, _mt) in self.lib_sigs.items() if not os.path.exists(path)]
            seen_now = set()
            seen_dirs = set()
            now_ts = time.time()

            # Record base roots first so the 64-dir watcher cap always includes top-level roots
            for folder in self.folders:
                if folder and os.path.isdir(folder):
                    nf = _norm_path(folder)
                    if nf not in seen_dirs and len(discovered_dirs) < 64:
                        seen_dirs.add(nf)
                        discovered_dirs.append(folder)

            for folder in self.folders:
                if not folder or not os.path.isdir(folder):
                    continue
                for root, dirs, files in os.walk(folder):
                    dirs[:] = sorted([d for d in dirs if not d.startswith(".")])
                    nr = _norm_path(root)
                    if nr not in seen_dirs and len(discovered_dirs) < 64:
                        seen_dirs.add(nr)
                        discovered_dirs.append(root)
                    for fname in sorted(files):
                        if not is_supported_audio(fname):
                            continue
                        full = os.path.join(root, fname)
                        np_ = _norm_path(full)
                        if np_ in seen_now:
                            continue
                        seen_now.add(np_)
                        try:
                            st = os.stat(np_)
                        except OSError:
                            continue
                        if st.st_size < 1024:
                            continue
                        ex = self.lib_sigs.get(np_)
                        if ex is not None and ex[1] == st.st_size and abs(ex[2] - st.st_mtime) < 0.001:
                            continue

                        prev = self.pending.get(np_)
                        # Already-complete dropped files (mtime >= 1.5s old) or explicit manual Refresh import immediately
                        file_age = now_ts - st.st_mtime
                        if self.immediate or (prev is None and file_age >= 1.5):
                            fails = prev[3] if (prev is not None and prev[0] == st.st_size and prev[1] == st.st_mtime_ns) else 0
                            if fails >= 3 and not self.immediate:
                                continue
                            if probe_audio_readable(full):
                                ready_files.append(full)
                                self.pending.pop(np_, None)
                            else:
                                self.pending[np_] = (st.st_size, st.st_mtime_ns, 0, fails + 1)
                            continue

                        if prev is not None and prev[0] == st.st_size and prev[1] == st.st_mtime_ns:
                            polls, fails = prev[2] + 1, prev[3]
                            if fails >= 3:
                                # Quarantined corrupt/unreadable file until size/mtime changes
                                continue
                            if polls >= 2:
                                if probe_audio_readable(full):
                                    ready_files.append(full)
                                    self.pending.pop(np_, None)
                                else:
                                    self.pending[np_] = (st.st_size, st.st_mtime_ns, 0, fails + 1)
                            else:
                                self.pending[np_] = (st.st_size, st.st_mtime_ns, polls, fails)
                        else:
                            self.pending[np_] = (st.st_size, st.st_mtime_ns, 1, 0)

            for k in list(self.pending.keys()):
                if k not in seen_now:
                    self.pending.pop(k, None)
        except Exception:
            pass
        finally:
            self.signals.scanDone.emit(ready_files, missing, self.pending, discovered_dirs)


class _WavGenWorker(QThread):
    progress = pyqtSignal(float, str)       # (pct, detail)
    finishedPaths = pyqtSignal(list, dict)  # (paths, params)
    cancelled = pyqtSignal(list, dict)      # (partial_paths, params)
    failed = pyqtSignal(str)

    def __init__(self, params: dict) -> None:
        super().__init__()
        self.params = dict(params)
        self._lock = threading.Lock()
        self._cancel_flag = False
        self._proc: Optional[subprocess.Popen] = None
        self._cancel_file: str = ""

    def request_cancel(self) -> None:
        # Write cancel.flag only so the YuE2 worker catches YuE2CancelledError, cleans up .wav.tmp,
        # and emits any already-completed tracks instead of dying abruptly via TerminateProcess!
        with self._lock:
            self._cancel_flag = True
            cfile = self._cancel_file
        if cfile:
            try:
                with open(cfile, "w", encoding="utf-8") as f:
                    f.write("cancel")
            except Exception:
                pass

    def force_kill(self) -> None:
        with self._lock:
            self._cancel_flag = True
            proc = self._proc
        if proc is not None and proc.poll() is None:
            try:
                proc.kill()
            except Exception:
                pass

    @staticmethod
    def _build_worker_command(job_path: str) -> List[str]:
        if is_frozen():
            return [sys.executable, "--yue2-worker", job_path]
        py_exe = sys.executable
        if sys.platform == "win32" and py_exe.lower().endswith("pythonw.exe"):
            alt = py_exe[:-5] + ".exe"
            if os.path.isfile(alt):
                py_exe = alt
        run_py = os.path.join(get_bundle_dir(), "run.py")
        return [py_exe, run_py, "--yue2-worker", job_path]

    def _run_yue2_subprocess(self) -> None:
        """Run YuE2-3B-ONNX in an isolated BELOW_NORMAL priority child process (zero GIL/audio interference)."""
        tmp_dir = tempfile.mkdtemp(prefix="genmix_yue2_")
        job_path = os.path.join(tmp_dir, "job.json")
        cfile = os.path.join(tmp_dir, "cancel.flag")
        payload = dict(self.params)
        payload["use_gpu"] = True
        payload["cancel_flag_path"] = cfile
        payload["parent_pid"] = os.getpid()

        job_handle: Optional[int] = None
        proc: Optional[subprocess.Popen] = None
        try:
            with self._lock:
                if self._cancel_flag:
                    self.cancelled.emit([], self.params)
                    return
                self._cancel_file = cfile

            with open(job_path, "w", encoding="utf-8") as f:
                json.dump(payload, f)

            creationflags = 0
            if sys.platform == "win32":
                creationflags = (
                    getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
                    | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
                )

            env = dict(os.environ)
            env["PYTHONUTF8"] = "1"
            env["PYTHONIOENCODING"] = "utf-8"

            cmd = self._build_worker_command(job_path)
            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
                creationflags=creationflags,
            )
            job_handle = _assign_kill_on_close_job(proc)

            with self._lock:
                self._proc = proc
                cancelled_mid_spawn = self._cancel_flag
            if cancelled_mid_spawn:
                try:
                    with open(cfile, "w", encoding="utf-8") as f:
                        f.write("cancel")
                except Exception:
                    pass

            result_type: Optional[str] = None
            result_paths: List[str] = []
            result_error: str = ""
            err_tail: collections.deque[str] = collections.deque(maxlen=30)

            assert proc.stdout is not None
            for raw_line in proc.stdout:
                line = raw_line.strip()
                if not line:
                    continue
                idx = line.find(YUE2_IPC_PREFIX)
                if idx < 0:
                    err_tail.append(line)
                    continue
                try:
                    msg = json.loads(line[idx + len(YUE2_IPC_PREFIX) :])
                except Exception:
                    continue
                mtype = msg.get("type")
                if mtype == "progress":
                    self.progress.emit(float(msg.get("pct", 0.0)), str(msg.get("detail", "")))
                elif mtype == "track_done":
                    tp = str(msg.get("path") or "")
                    if tp and tp not in result_paths:
                        result_paths.append(tp)
                elif mtype == "done":
                    result_type = "done"
                    result_paths = list(msg.get("paths") or result_paths)
                elif mtype == "cancelled":
                    result_type = "cancelled"
                    result_paths = list(msg.get("paths") or result_paths)
                elif mtype == "error":
                    result_type = "error"
                    result_error = str(msg.get("error", "Unknown YuE2 worker error"))

            ret = proc.wait()

            if self._cancel_flag or result_type == "cancelled":
                self.cancelled.emit(result_paths, self.params)
            elif result_type == "done":
                self.finishedPaths.emit(result_paths, self.params)
            elif result_type == "error":
                self.failed.emit(result_error)
            elif ret != 0:
                detail = err_tail[-1] if err_tail else f"exit code {ret}"
                self.failed.emit(f"YuE2 worker failed ({detail})")
            elif result_paths:
                self.finishedPaths.emit(result_paths, self.params)
            else:
                self.failed.emit("YuE2 worker exited without returning generated tracks.")
        finally:
            if proc is not None and proc.poll() is None:
                try:
                    proc.kill()
                    proc.wait(timeout=3)
                except Exception:
                    pass
            if proc is not None and proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass
            _close_win_handle(job_handle)
            with self._lock:
                self._proc = None
                self._cancel_file = ""
            for p in (job_path, cfile):
                try:
                    if os.path.exists(p):
                        os.remove(p)
                except OSError:
                    pass
            try:
                os.rmdir(tmp_dir)
            except OSError:
                pass

    def run(self) -> None:
        engine = self.params.get("engine", "synth")
        try:
            if engine == "yue2":
                self._run_yue2_subprocess()
                return
            paths = generate_wav_tracks(
                output_dir=self.params["output_dir"],
                genre=self.params["genre"],
                duration_sec=self.params["duration_sec"],
                count=self.params["count"],
            )
            if self._cancel_flag:
                self.cancelled.emit(paths, self.params)
            else:
                self.finishedPaths.emit(paths, self.params)
        except YuE2CancelledError:
            self.cancelled.emit([], self.params)
        except Exception as exc:
            self.failed.emit(str(exc))


class AnalysisWorker(QThread):
    """Background worker analyzing queued audio files with deck-load priority & retry cleanup."""

    analysisFinished = pyqtSignal(str, object)  # (norm_path, TrackAnalysis)
    analysisFailed = pyqtSignal(str, str)       # (norm_path, error_msg)

    def __init__(self, analyzer: TrackAnalyzer) -> None:
        super().__init__()
        self.analyzer = analyzer
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._dq: collections.deque[str] = collections.deque()
        self._in_flight: Optional[str] = None
        self._seen_sig: Dict[str, Tuple[int, int]] = {}
        self._running = True

    @property
    def pending_count(self) -> int:
        with self._lock:
            return len(self._dq) + (1 if self._in_flight is not None else 0)

    def enqueue(self, path: str, size: int, mtime_ns: int, front: bool = False) -> bool:
        np_ = _norm_path(path)
        sig = (size, mtime_ns)
        with self._cond:
            if self._seen_sig.get(np_) == sig:
                if front and np_ in self._dq:
                    self._dq.remove(np_)
                    self._dq.appendleft(np_)
                    self._cond.notify()
                return False
            self._seen_sig[np_] = sig
            if np_ in self._dq:
                self._dq.remove(np_)
            if front:
                self._dq.appendleft(np_)
            else:
                self._dq.append(np_)
            self._cond.notify()
        return True

    def prioritize(self, path: str) -> None:
        """Jump a track loaded onto Deck A/B to the very front of the background analysis queue."""
        np_ = _norm_path(path)
        with self._cond:
            if np_ == self._in_flight:
                return
            if np_ in self._dq:
                self._dq.remove(np_)
                self._dq.appendleft(np_)
                self._cond.notify()
                return
            if np_ in self._seen_sig:
                return
        # Perform filesystem stat outside self._cond so GUI never stalls on slow network/USB drives
        try:
            if not os.path.isfile(np_):
                return
            st = os.stat(np_)
            sig = (st.st_size, st.st_mtime_ns)
        except OSError:
            return
        with self._cond:
            if np_ == self._in_flight or np_ in self._seen_sig:
                return
            self._seen_sig[np_] = sig
            self._dq.appendleft(np_)
            self._cond.notify()

    def forget(self, norm_path: str) -> None:
        with self._lock:
            self._seen_sig.pop(norm_path, None)
            if norm_path in self._dq:
                self._dq.remove(norm_path)

    def stop_worker(self) -> None:
        with self._cond:
            self._running = False
            self._cond.notify_all()
        self.wait(2500)

    def run(self) -> None:
        while True:
            with self._cond:
                while self._running and not self._dq:
                    self._cond.wait(timeout=0.4)
                if not self._running:
                    break
                if not self._dq:
                    continue
                path = self._dq.popleft()
                self._in_flight = path
                run_sig = self._seen_sig.get(path)
            try:
                an = self.analyzer.analyze(path, use_cache=True)
                with self._lock:
                    if self._in_flight == path:
                        self._in_flight = None
                self.analysisFinished.emit(path, an)
            except Exception as exc:
                with self._lock:
                    # Only clear signature if a newer overwritten version wasn't enqueued while analyzing
                    if self._seen_sig.get(path) == run_sig:
                        self._seen_sig.pop(path, None)
                    if self._in_flight == path:
                        self._in_flight = None
                self.analysisFailed.emit(path, str(exc))
            finally:
                with self._lock:
                    if self._in_flight == path:
                        self._in_flight = None


class CopilotWorker(QThread):
    """Runs offline or Gemini DJ Copilot queries off the main GUI thread with safe error handling."""

    responseReady = pyqtSignal(object)  # DJCopilotResponse

    def __init__(
        self,
        copilot: DJCopilot,
        prompt: str,
        library: List[TrackInfo],
        deck_a_summary: str,
        deck_b_summary: str,
        master_bpm: float,
        active_deck_id: str,
        use_gemini: bool,
    ) -> None:
        super().__init__()
        self.copilot = copilot
        self.prompt = prompt
        self.library = library
        self.deck_a_summary = deck_a_summary
        self.deck_b_summary = deck_b_summary
        self.master_bpm = master_bpm
        self.active_deck_id = active_deck_id
        self.use_gemini = use_gemini

    def run(self) -> None:
        try:
            resp = self.copilot.process_prompt(
                self.prompt,
                self.library,
                self.deck_a_summary,
                self.deck_b_summary,
                self.master_bpm,
                active_deck_id=self.active_deck_id,
                use_gemini=self.use_gemini,
            )
        except Exception as exc:
            resp = DJCopilotResponse(reply=f"AI Copilot error: {exc}")
        self.responseReady.emit(resp)


class _MasterVolSlider(QSlider):
    def mouseDoubleClickEvent(self, event) -> None:
        self.setValue(88)
        event.accept()


class MinimalMixWindow(QMainWindow):
    """Main 2-Deck Pro Traktor-style DJ Application Window."""

    def __init__(self, start_audio: bool = True, ephemeral: bool = False) -> None:
        super().__init__()
        self._ephemeral = bool(ephemeral)
        self._ephemeral_dir: Optional[str] = (
            tempfile.mkdtemp(prefix="genmix_smoke_") if self._ephemeral else None
        )
        self.setWindowTitle(f"GenMix Pro v{APP_VERSION} - DJ Studio")
        self.resize(1440, 860)
        self.setMinimumSize(1160, 700)

        if self._ephemeral and self._ephemeral_dir:
            data_root = self._ephemeral_dir
            docs_root = self._ephemeral_dir
            self.settings = QSettings(
                os.path.join(self._ephemeral_dir, "settings.ini"),
                QSettings.Format.IniFormat,
            )
        else:
            data_root = get_user_data_dir()
            docs_root = get_documents_dir()
            self.settings = QSettings("GenMix", "GenMixPro")
            if not self.settings.allKeys():
                _legacy_settings = QSettings("MinimalMix", "MinimalMixPro")
                for _lk in _legacy_settings.allKeys():
                    self.settings.setValue(_lk, _legacy_settings.value(_lk))
                if self.settings.allKeys():
                    self.settings.sync()

        self.recordings_dir = os.path.join(docs_root, "Recordings")
        self.demo_dir = os.path.join(docs_root, "Generated_WAVs" if docs_root != data_root else "Demo_WAVs")
        self.preview_cache_dir = os.path.join(data_root, ".preview_cache")
        self.midi_mappings_dir = os.path.join(data_root, "midi_mappings")
        self.cues_store_path = os.path.join(data_root, ".analysis_cache", "hot_cues.json")

        # Core Engines + Persisted Multi-Provider AI Config
        self.mixer = MixerEngine()
        self.analyzer = TrackAnalyzer(
            cache_dir=os.path.join(data_root, ".analysis_cache") if self._ephemeral else None
        )
        saved_prov = str(self.settings.value("ai_provider", "") or "")
        saved_url = str(self.settings.value("ai_base_url", "http://localhost:11434") or "http://localhost:11434")
        saved_model = str(self.settings.value("ai_model", "gemini-4-hydrogen") or "gemini-4-hydrogen")
        saved_key = str(self.settings.value("ai_api_key", self.settings.value("gemini_api_key", "")) or "")
        if not saved_prov:
            env_g = os.environ.get("GEMINI_API_KEY", "").strip()
            if saved_key or env_g:
                saved_prov = "gemini"
                saved_key = saved_key or env_g
            else:
                saved_prov = "offline"
        self.copilot = DJCopilot(
            config=AIProviderConfig(
                provider=saved_prov,
                base_url=saved_url,
                api_key=saved_key,
                model=saved_model,
            )
        )

        self.library: Dict[str, TrackInfo] = {}
        self._saved_hot_cues: Dict[str, List[dict]] = self._load_hot_cues_store()
        self.default_media_dir: str = ""
        self.watched_folder: str = ""
        self._watch_enabled: bool = True
        self._watch_scan_busy: bool = False
        self._watch_rescan_queued: bool = False
        self._watch_rescan_force: bool = False
        self._manual_refresh_pending: bool = False
        self._fs_watcher = QFileSystemWatcher(self)
        self._fs_watcher.directoryChanged.connect(self._on_fs_directory_changed)
        self._fs_debounce = QTimer(self)
        self._fs_debounce.setSingleShot(True)
        self._fs_debounce.setInterval(250)
        self._fs_debounce.timeout.connect(self._scan_watched_folder)
        # Pending file stability tracker: {norm_path: (size, mtime_ns, stable_polls, fail_count)}
        self._pending_watch: Dict[str, Tuple[int, int, int, int]] = {}
        self._preferred_audio_device: str = ""
        self._preferred_midi_in: str = ""
        self._preferred_midi_out: str = ""

        # Async Worker Pools & State
        self._pool = QThreadPool.globalInstance()
        self._deck_load_seq: Dict[str, int] = {"A": 0, "B": 0}
        self._live_workers: List[QThread] = []
        self._demo_worker: Optional[_WavGenWorker] = None
        self._last_tick_time = time.monotonic()
        self._last_master_bpm_str = ""
        self._last_rec_str = ""
        self._last_queue_sig: Optional[Tuple] = None
        self._last_deck_paths: Tuple[str, str] = ("", "")
        self._last_midi_open: bool = False

        self.automix = AutoMixEngine(
            mixer=self.mixer,
            load_track_fn=self._load_track_sync_fallback,
            log_fn=self._on_automix_log,
            preload_track_fn=self.load_track_async,
        )

        # Hardware USB-MIDI DJ Controller Manager (Pioneer / Numark / Denon / Traktor / MIDI Learn)
        self.midi_mgr = MidiControllerManager(
            mixer=self.mixer,
            automix=self.automix,
            mappings_dir=self.midi_mappings_dir,
            on_automix_toggle=lambda: self._on_toggle_automix(not self.automix.enabled),
            on_mix_now=lambda: self._on_mix_now(self.automix.default_style, self.automix.default_bars),
            parent=self,
        )
        self._tick_counter: int = 0
        self._midi_flash_ticks: int = 0

        self.analysis_worker = AnalysisWorker(self.analyzer)
        self.analysis_worker.analysisFinished.connect(self._on_analysis_finished)
        self.analysis_worker.analysisFailed.connect(self._on_analysis_failed)
        self.analysis_worker.start(QThread.Priority.LowPriority)

        self._build_ui()
        self._wire_signals()
        self._setup_shortcuts()
        self._restore_settings()

        if start_audio:
            self._start_audio_from_saved_device()

        # 30 FPS Monotonic UI + AI Auto-Mix Timer
        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)
        self._ui_timer.timeout.connect(self._on_tick)
        self._ui_timer.start()

        # File-Stability Watcher Timer (every 2s)
        self._watch_timer = QTimer(self)
        self._watch_timer.setInterval(2000)
        self._watch_timer.timeout.connect(self._scan_watched_folder)
        self._watch_timer.start()

        self.ai_panel.append_log(
            "GenMix AI",
            "Ready! Open your music folder (toggle Auto-Watch for live imports), "
            "drag WAV/MP3/M4A files onto Deck A/B, or click 'Generate WAVs…' to create custom-length tracks by genre.",
            "#00E676",
        )
        if not self._ephemeral:
            startup_folders = self._active_watch_folders()
            if startup_folders:
                for idx_f, fpath in enumerate(startup_folders):
                    self.load_folder(
                        fpath,
                        update_watch_folder=(idx_f == 0 and (not self.watched_folder or not os.path.isdir(self.watched_folder))),
                    )
            elif os.path.isdir(self.demo_dir):
                self.load_folder(
                    self.demo_dir,
                    update_watch_folder=(not self.watched_folder or not os.path.isdir(self.watched_folder)),
                )
            self._sync_fs_watcher()

    # ------------------------------------------------------------------
    # UI Construction
    # ------------------------------------------------------------------
    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        main_lay = QVBoxLayout(central)
        main_lay.setContentsMargins(6, 0, 6, 6)
        main_lay.setSpacing(5)

        # 1. Top Hardware Header Bar
        top_bar = QFrame()
        top_bar.setObjectName("TopBar")
        top_bar.setFixedHeight(44)
        tb = QHBoxLayout(top_bar)
        tb.setContentsMargins(10, 4, 10, 4)
        tb.setSpacing(8)

        brand = QLabel("GENMIX PRO")
        brand.setStyleSheet("font-size: 14px; font-weight: 900; letter-spacing: 1.4px; color: #EEF2F7;")
        tb.addWidget(brand)

        sub = QLabel("AI GEN DJ CONSOLE")
        sub.setStyleSheet("font-size: 10px; font-weight: 700; color: #00D4FF; letter-spacing: 1px;")
        tb.addWidget(sub)

        self.master_bpm_lbl = QLabel("MASTER  124.0 BPM")
        self.master_bpm_lbl.setObjectName("ReadoutMono")
        self.master_bpm_lbl.setStyleSheet(
            "font-family: Consolas, monospace; font-size: 12px; font-weight: 800; color: #00E676; "
            "background: #090B10; border: 1px solid #243830; border-radius: 4px; padding: 2px 9px;"
        )
        tb.addWidget(self.master_bpm_lbl)

        # Persistent High-Contrast Audio Error Banner (hidden when audio healthy)
        self.audio_err_btn = QPushButton("⚠ AUDIO OFFLINE — RETRY")
        self.audio_err_btn.setObjectName("AudioErrBtn")
        self.audio_err_btn.setVisible(False)
        self.audio_err_btn.clicked.connect(self._retry_audio)
        tb.addWidget(self.audio_err_btn)

        tb.addStretch(1)

        mv_lbl = QLabel("MASTER")
        mv_lbl.setObjectName("SectionTitle")
        tb.addWidget(mv_lbl)

        self.master_vol_slider = _MasterVolSlider(Qt.Orientation.Horizontal)
        self.master_vol_slider.setRange(0, 120)
        self.master_vol_slider.setValue(int(self.mixer.master_volume * 100))
        self.master_vol_slider.setFixedWidth(90)
        self.master_vol_slider.setToolTip("Master Output Volume (Double-click resets to 88%)")
        self.master_vol_slider.valueChanged.connect(self._on_master_vol_changed)
        tb.addWidget(self.master_vol_slider)

        self.master_vol_lbl = QLabel("88%")
        self.master_vol_lbl.setStyleSheet("font-family: Consolas, monospace; font-size: 10px; color: #A3B3C9;")
        self.master_vol_lbl.setFixedWidth(32)
        tb.addWidget(self.master_vol_lbl)

        dev_lbl = QLabel("AUDIO OUT")
        dev_lbl.setObjectName("SectionTitle")
        tb.addWidget(dev_lbl)

        self.device_combo = QComboBox()
        self.device_combo.setMinimumWidth(160)
        self.device_combo.setMaximumWidth(230)
        self._populate_audio_devices()
        self.device_combo.currentIndexChanged.connect(self._on_device_changed)
        tb.addWidget(self.device_combo)

        self.refresh_dev_btn = QPushButton("↻")
        self.refresh_dev_btn.setFixedWidth(28)
        self.refresh_dev_btn.setToolTip("Refresh audio output devices (USB interfaces / headphones)")
        self.refresh_dev_btn.clicked.connect(self._on_refresh_devices)
        tb.addWidget(self.refresh_dev_btn)

        self.midi_btn = QPushButton("MIDI")
        self.midi_btn.setFixedWidth(58)
        self.midi_btn.setToolTip("Connect Pioneer DDJ-FLX10 / Numark / Denon / Traktor USB-MIDI Controller & MIDI Learn")
        self.midi_btn.clicked.connect(self._open_midi_manager)
        tb.addWidget(self.midi_btn)

        self.rec_btn = QPushButton("● REC WAV")
        self.rec_btn.setObjectName("RecBtn")
        self.rec_btn.setCheckable(True)
        self.rec_btn.setFixedWidth(96)
        self.rec_btn.setToolTip("Record live mixed stereo master output to 24-bit WAV in Recordings/")
        self.rec_btn.clicked.connect(self._on_rec_toggled)
        tb.addWidget(self.rec_btn)

        help_btn = QPushButton("?")
        help_btn.setFixedWidth(26)
        help_btn.setToolTip("Keyboard Shortcuts & Quick Help")
        help_btn.clicked.connect(self._show_shortcuts_help)
        tb.addWidget(help_btn)

        main_lay.addWidget(top_bar)

        # 2. Main Vertical Splitter
        self.v_split = QSplitter(Qt.Orientation.Vertical)

        upper = QWidget()
        up_lay = QHBoxLayout(upper)
        up_lay.setContentsMargins(0, 0, 0, 0)
        up_lay.setSpacing(5)

        self.deck_a_panel = DeckPanel("A", self.mixer)
        self.mixer_panel = MixerPanel(self.mixer)
        self.deck_b_panel = DeckPanel("B", self.mixer)

        up_lay.addWidget(self.deck_a_panel, 1)
        up_lay.addWidget(self.mixer_panel, 0)
        up_lay.addWidget(self.deck_b_panel, 1)
        self.v_split.addWidget(upper)

        self.lower_split = QSplitter(Qt.Orientation.Horizontal)
        self.left_tabs = QTabWidget()
        self.library_panel = LibraryPanel()
        self.store_panel = StorePanel(preview_cache_dir=self.preview_cache_dir)
        self.left_tabs.addTab(self.library_panel, "Local Library (WAV/MP3/M4A)")
        self.left_tabs.addTab(self.store_panel, "Online Stores & Previews")

        self.ai_panel = AIPanel(initial_cfg=self.copilot.config)
        self.ai_panel.set_provider_status(self.copilot.config, self.copilot.llm_enabled, self.copilot.status_label())
        self.lower_split.addWidget(self.left_tabs)
        self.lower_split.addWidget(self.ai_panel)
        self.lower_split.setSizes([720, 720])
        self.v_split.addWidget(self.lower_split)

        self.v_split.setSizes([470, 320])
        main_lay.addWidget(self.v_split, 1)

        self.status_lbl = QLabel("Ready")
        self.status_lbl.setStyleSheet("color: #A3B3C9; font-size: 11px; padding-left: 6px;")
        self.statusBar().addWidget(self.status_lbl, 1)
        self.statusBar().setStyleSheet("background: #0E1118; border-top: 1px solid #1E2636;")

    def _wire_signals(self) -> None:
        self.deck_a_panel.fileDropped.connect(self._on_library_load_deck)
        self.deck_b_panel.fileDropped.connect(self._on_library_load_deck)
        self.deck_a_panel.hotCuesChanged.connect(self._persist_deck_hot_cues)
        self.deck_b_panel.hotCuesChanged.connect(self._persist_deck_hot_cues)
        self.mixer_panel.manualTakeoverRequested.connect(self._on_manual_takeover)

        self.library_panel.openFolderRequested.connect(self.load_folder)
        self.library_panel.defaultMediaPathChanged.connect(self._on_default_media_path_changed)
        self.library_panel.addFilesRequested.connect(self.add_audio_files)
        self.library_panel.watchFolderToggled.connect(self._on_watch_toggled)
        self.library_panel.refreshLibraryRequested.connect(self._on_refresh_library)
        self.library_panel.generateDemoRequested.connect(self._on_generate_demo)
        self.library_panel.loadDeckRequested.connect(self._on_library_load_deck)
        self.library_panel.addToQueueRequested.connect(self._on_add_to_queue)

        self.store_panel.auditionFileReady.connect(self._on_store_preview_ready)
        self.store_panel.watchFolderRequested.connect(self._on_store_watch_folder)
        self.store_panel.regionChanged.connect(self._on_store_region_changed)
        self.store_panel.statusMessage.connect(self._status_bar_msg)
        self.midi_mgr.activityPulse.connect(self._on_midi_pulse)
        self.midi_mgr.hotCuesChanged.connect(self._persist_deck_hot_cues)

        self.ai_panel.toggleAutoMixRequested.connect(self._on_toggle_automix)
        self.ai_panel.mixNowRequested.connect(self._on_mix_now)
        self.ai_panel.buildSetRequested.connect(self._on_build_set)
        self.ai_panel.clearQueueRequested.connect(self._on_clear_queue)
        self.ai_panel.removeQueueIndexRequested.connect(self._on_remove_queue_index)
        self.ai_panel.moveQueueItemRequested.connect(self._on_move_queue_item)
        self.ai_panel.editQueueItemRequested.connect(self._on_edit_queue_item)
        self.ai_panel.filesDroppedToQueue.connect(self._on_files_dropped_to_queue)
        self.ai_panel.styleDefaultsChanged.connect(self._on_style_defaults)
        self.ai_panel.loopQueueToggled.connect(lambda c: setattr(self.automix, "loop_queue", c))
        self.ai_panel.promptSubmitted.connect(self._on_ai_prompt)
        self.ai_panel.aiConfigUpdated.connect(self._on_ai_config_updated)

    def _setup_shortcuts(self) -> None:
        QShortcut(QKeySequence("Ctrl+1"), self).activated.connect(self.mixer.deck_a.toggle_play)
        QShortcut(QKeySequence("Ctrl+2"), self).activated.connect(self.mixer.deck_b.toggle_play)
        QShortcut(QKeySequence("Ctrl+Shift+1"), self).activated.connect(self.mixer.deck_a.cue_action)
        QShortcut(QKeySequence("Ctrl+Shift+2"), self).activated.connect(self.mixer.deck_b.cue_action)
        QShortcut(QKeySequence("Ctrl+S"), self).activated.connect(self._sync_non_master_deck)
        QShortcut(QKeySequence("Ctrl+M"), self).activated.connect(
            lambda: self._on_mix_now(self.automix.default_style, self.automix.default_bars)
        )
        QShortcut(QKeySequence("Ctrl+F"), self).activated.connect(self._focus_active_search)
        QShortcut(QKeySequence("Ctrl+L"), self).activated.connect(lambda: self.mixer.deck_a.set_loop())
        QShortcut(QKeySequence("Ctrl+Shift+L"), self).activated.connect(lambda: self.mixer.deck_b.set_loop())

    def _show_shortcuts_help(self) -> None:
        QMessageBox.information(
            self,
            "GenMix Pro — Shortcuts & Controls",
            "Keyboard Shortcuts:\n"
            "• Ctrl+1 / Ctrl+2 : Play / Pause Deck A / B\n"
            "• Ctrl+Shift+1 / 2 : CUE Deck A / B\n"
            "• Ctrl+S : Beat-Sync slave deck to Master\n"
            "• Ctrl+M : Trigger AI Auto-Mix transition now\n"
            "• Ctrl+L / Ctrl+Shift+L : Toggle Beat Loop Deck A / B\n"
            "• Ctrl+F : Focus Library Search\n\n"
            "Mouse Tips:\n"
            "• Knobs: Drag vertically · Shift+Drag fine · Double-click or Right-click reset\n"
            "• Waveforms: Drag to scrub · Scroll wheel to zoom beatgrid · Click overview to seek\n"
            "• Library: Drag rows onto Deck A, Deck B, or AI Queue · Click column headers to sort\n"
            "• AI Queue: Double-click item to change transition style/bars · Delete removes",
        )

    def _status_bar_msg(self, msg: str) -> None:
        self.status_lbl.setText(msg)

    def _focus_active_search(self) -> None:
        if self.left_tabs.currentIndex() == 1:
            self.store_panel.search_edit.setFocus()
            self.store_panel.search_edit.selectAll()
        else:
            self.library_panel.search_edit.setFocus()
            self.library_panel.search_edit.selectAll()

    def _retire_worker(self, w: QThread) -> None:
        if w in self._live_workers:
            self._live_workers.remove(w)
        if self._demo_worker is w:
            self._demo_worker = None
        w.deleteLater()

    def _read_int_setting(self, key: str, default: int) -> int:
        try:
            return int(self.settings.value(key, default))
        except (TypeError, ValueError):
            return default

    def _on_store_region_changed(self, cc: str) -> None:
        self.settings.setValue("store_region", cc)
        self.settings.sync()

    # ------------------------------------------------------------------
    # Settings & Hot Cue Persistence
    # ------------------------------------------------------------------
    def _restore_settings(self) -> None:
        geom = self.settings.value("window_geometry")
        if isinstance(geom, QByteArray):
            self.restoreGeometry(geom)
        v_state = self.settings.value("v_split_state")
        if isinstance(v_state, QByteArray):
            self.v_split.restoreState(v_state)
        l_state = self.settings.value("lower_split_state")
        if isinstance(l_state, QByteArray):
            self.lower_split.restoreState(l_state)

        mv = self._read_int_setting("master_vol", 88)
        self.master_vol_slider.setValue(max(0, min(120, mv)))

        curve = str(self.settings.value("crossfader_curve", "constant_power") or "constant_power")
        self.mixer_panel.set_curve_silent(curve)

        style = str(self.settings.value("automix_style", "smart_auto") or "smart_auto")
        bars = self._read_int_setting("automix_bars", 16)
        self.automix.default_style = style
        self.automix.default_bars = bars
        self.ai_panel.sync_defaults(style, bars)

        def_media = str(self.settings.value("default_media_dir", "") or "").strip()
        if def_media:
            self.default_media_dir = def_media
            self.library_panel.set_default_media_dir(def_media)
            if os.path.isdir(def_media):
                self.recordings_dir = os.path.join(def_media, "Recordings")

        folder = str(self.settings.value("watched_folder", "") or "").strip()
        if folder and os.path.isdir(folder):
            self.watched_folder = folder
            self.library_panel.set_watched_folder_label(folder)
        elif self.default_media_dir and os.path.isdir(self.default_media_dir):
            self.watched_folder = self.default_media_dir
            self.library_panel.set_watched_folder_label(self.default_media_dir)
        watch_raw = self.settings.value("watch_enabled", "true")
        watch_on = str(watch_raw if watch_raw is not None else "true").lower() == "true"
        self._watch_enabled = watch_on
        self.library_panel.watch_btn.blockSignals(True)
        self.library_panel.watch_btn.setChecked(watch_on)
        self.library_panel.watch_btn.blockSignals(False)

        self._preferred_audio_device = str(self.settings.value("audio_device_name", "") or "")

        # Restore MIDI mapping & auto-reconnect last USB controller if plugged in
        if not self.midi_mgr.load_custom_mapping():
            saved_preset = str(self.settings.value("midi_preset", "pioneer_ddj") or "pioneer_ddj")
            self.midi_mgr.load_preset(saved_preset)
        saved_midi_in = str(self.settings.value("midi_in_device", "") or "")
        saved_midi_out = str(self.settings.value("midi_out_device", "") or "")
        self._preferred_midi_in = saved_midi_in
        self._preferred_midi_out = saved_midi_out
        if not self._ephemeral:
            if saved_midi_in:
                for dev_id, name in self.midi_mgr.list_inputs():
                    if name == saved_midi_in:
                        self.midi_mgr.connect_input(dev_id, name)
                        break
            if saved_midi_out:
                for dev_id, name in self.midi_mgr.list_outputs():
                    if name == saved_midi_out:
                        self.midi_mgr.connect_output(dev_id, name)
                        break
        saved_region = str(self.settings.value("store_region", "") or "")
        if saved_region:
            self.store_panel.set_country_code(saved_region, emit_signal=False)

        self._last_midi_open = self.midi_mgr.midi_in.is_open
        self._update_midi_button()

    def _save_settings(self) -> None:
        self.settings.setValue("window_geometry", self.saveGeometry())
        self.settings.setValue("v_split_state", self.v_split.saveState())
        self.settings.setValue("lower_split_state", self.lower_split.saveState())
        self.settings.setValue("master_vol", self.master_vol_slider.value())
        self.settings.setValue("crossfader_curve", self.mixer.crossfader_curve)
        self.settings.setValue("automix_style", self.automix.default_style)
        self.settings.setValue("automix_bars", self.automix.default_bars)
        self.settings.setValue("default_media_dir", self.default_media_dir)
        self.settings.setValue("watched_folder", self.watched_folder)
        self.settings.setValue("watch_enabled", "true" if self._watch_enabled else "false")
        self.settings.setValue("audio_device_name", self._preferred_audio_device or self.device_combo.currentText())
        self.settings.setValue("ai_provider", self.copilot.config.provider)
        self.settings.setValue("ai_base_url", self.copilot.config.base_url)
        self.settings.setValue("ai_model", self.copilot.config.model)
        self.settings.setValue("ai_api_key", self.copilot.config.api_key)
        self.settings.setValue("midi_preset", self.midi_mgr.preset_key)
        self.settings.setValue("midi_in_device", self._preferred_midi_in)
        self.settings.setValue("midi_out_device", self._preferred_midi_out)
        self.settings.setValue("store_region", self.store_panel.current_country_code())
        self.settings.sync()

    def _load_hot_cues_store(self) -> Dict[str, List[dict]]:
        try:
            if os.path.exists(self.cues_store_path):
                with open(self.cues_store_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if isinstance(data, dict):
                        return data
        except Exception:
            pass
        return {}

    def _track_cue_key(self, path: str) -> str:
        return hashlib.sha1(_norm_path(path).encode("utf-8")).hexdigest()

    def _get_saved_cues_for(self, path: str) -> Optional[Dict[int, CuePoint]]:
        key = self._track_cue_key(path)
        if key not in self._saved_hot_cues:
            return None
        raw = self._saved_hot_cues.get(key)
        if not isinstance(raw, list):
            return None
        res: Dict[int, CuePoint] = {}
        for item in raw:
            try:
                idx = int(item["index"])
                t_sec = float(item["time_sec"])
                if not math.isfinite(t_sec):
                    continue
                res[idx] = CuePoint(idx, t_sec, str(item["name"]), str(item["color"]))
            except (KeyError, TypeError, ValueError):
                continue
        return res

    def _persist_deck_hot_cues(self, deck_id: str) -> None:
        d = self.mixer.get_deck(deck_id)
        if not d.track:
            return
        k = self._track_cue_key(d.track.path)
        self._saved_hot_cues[k] = [
            {"index": c.index, "time_sec": c.time_sec, "name": c.name, "color": c.color}
            for c in d.hot_cues.values()
        ]
        tmp_path = self.cues_store_path + ".tmp"
        try:
            os.makedirs(os.path.dirname(self.cues_store_path), exist_ok=True)
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(self._saved_hot_cues, f)
            os.replace(tmp_path, self.cues_store_path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass

    # ------------------------------------------------------------------
    # Audio Device & Master Volume Controls
    # ------------------------------------------------------------------
    def _populate_audio_devices(self) -> None:
        self.device_combo.blockSignals(True)
        self.device_combo.clear()
        self.device_combo.addItem("System Default Output", None)
        for dev_id, name in MixerEngine.list_output_devices():
            self.device_combo.addItem(name, dev_id)
        self.device_combo.blockSignals(False)

    def _start_audio_from_saved_device(self) -> None:
        saved_name = str(self.settings.value("audio_device_name", "") or "")
        dev_id = None
        if saved_name:
            idx = self.device_combo.findText(saved_name)
            if idx >= 0:
                self.device_combo.blockSignals(True)
                self.device_combo.setCurrentIndex(idx)
                self.device_combo.blockSignals(False)
                dev_id = self.device_combo.itemData(idx)
        self._start_audio_device(dev_id)

    def _start_audio_device(self, dev_id: Optional[int]) -> None:
        was_rec = self.mixer.recorder.recording
        ok = self.mixer.start(device=dev_id)
        if was_rec and not self.mixer.recorder.recording:
            self.rec_btn.blockSignals(True)
            self.rec_btn.setChecked(False)
            self.rec_btn.setText("● REC WAV")
            self.rec_btn.blockSignals(False)
            self.ai_panel.append_log("Recorder", "Stopped recording during audio device switch.", "#FFEA00")

        if ok:
            self.audio_err_btn.setVisible(False)
            ch_txt = "4-Ch Master+Cue" if self.mixer.output_channels >= 4 else "2-Ch Stereo"
            self._status_bar_msg(f"Audio Active ({ch_txt} / 44.1 kHz) — {self.device_combo.currentText()}")
        else:
            self.audio_err_btn.setVisible(True)
            self.audio_err_btn.setToolTip(f"Audio stream failed: {self.mixer.stream_error}")
            self._status_bar_msg(f"Audio Stream Error: {self.mixer.stream_error}")
            self.ai_panel.append_log("Audio Error", f"Could not open output device: {self.mixer.stream_error}", "#FF3D57")

    def _retry_audio(self) -> None:
        self._start_audio_device(self.device_combo.currentData())

    def _on_refresh_devices(self) -> None:
        cur_name = self.device_combo.currentText()
        self._populate_audio_devices()
        idx = self.device_combo.findText(cur_name)
        if idx >= 0:
            self.device_combo.blockSignals(True)
            self.device_combo.setCurrentIndex(idx)
            self.device_combo.blockSignals(False)
        self._status_bar_msg("Refreshed audio output devices.")

    def _on_device_changed(self, idx: int) -> None:
        self._preferred_audio_device = self.device_combo.currentText()
        self._start_audio_device(self.device_combo.itemData(idx))

    def _on_master_vol_changed(self, val: int) -> None:
        self.mixer.master_volume = val / 100.0
        self.master_vol_lbl.setText(f"{val}%")

    def _sync_non_master_deck(self) -> None:
        slave_id = "B" if self.mixer.deck_a.is_master else "A"
        self.mixer.sync_deck(slave_id, align_phase=True)

    # ------------------------------------------------------------------
    # Recursive Folder Scanner, File-Stability Watcher & Async Loading
    # ------------------------------------------------------------------
    def _collect_audio_files_recursive(self, folder: str) -> List[str]:
        found: List[str] = []
        for root, dirs, files in os.walk(folder):
            dirs[:] = sorted([d for d in dirs if not d.startswith(".")])
            for fname in sorted(files):
                if is_supported_audio(fname):
                    found.append(os.path.join(root, fname))
        return found

    def get_media_output_dir(self) -> str:
        """Return user's configured default media folder if set, else the built-in demo/generated folder."""
        if self.default_media_dir and os.path.isdir(self.default_media_dir):
            return self.default_media_dir
        return self.demo_dir

    def _on_default_media_path_changed(self, folder: str) -> None:
        if not folder or not os.path.isdir(folder):
            return
        self.default_media_dir = os.path.abspath(folder)
        self.recordings_dir = os.path.join(self.default_media_dir, "Recordings")
        self.settings.setValue("default_media_dir", self.default_media_dir)
        self.settings.sync()
        self.library_panel.set_default_media_dir(self.default_media_dir)
        self.load_folder(self.default_media_dir)
        self._status_bar_msg(f"Default media path saved for future sessions: {self.default_media_dir}")
        self.ai_panel.append_log(
            "Media Path",
            f"Default media path set to {self.default_media_dir} (saved for future sessions — used for startup library, generated WAVs & recordings).",
            "#00D4FF",
        )

    def load_folder(self, folder: str, update_watch_folder: bool = True) -> None:
        if not os.path.isdir(folder):
            return
        if update_watch_folder or not self.watched_folder or not os.path.isdir(self.watched_folder):
            self.watched_folder = os.path.abspath(folder)
            self.library_panel.set_watched_folder_label(self.watched_folder)
            self.settings.setValue("watched_folder", self.watched_folder)
            self.settings.sync()
        self._sync_fs_watcher()
        found = self._collect_audio_files_recursive(folder)
        if found:
            self.add_audio_files(found)
            self._status_bar_msg(f"Loaded {len(found)} audio files from {folder}")
        else:
            self._status_bar_msg(f"Watching {folder} (no audio files found yet)")

    def add_audio_files(self, paths: List[str]) -> None:
        changed = False
        for p in paths:
            np_ = _norm_path(p)
            if not os.path.isfile(np_):
                continue
            try:
                st = os.stat(np_)
            except OSError:
                continue
            existing = self.library.get(np_)
            if existing is None:
                info = TrackInfo(path=os.path.abspath(p), file_mtime=st.st_mtime, file_size=st.st_size, analyzing=True)
                self.library[np_] = info
                self.analysis_worker.enqueue(np_, st.st_size, st.st_mtime_ns)
                changed = True
            elif existing.file_size != st.st_size or abs(existing.file_mtime - st.st_mtime) > 0.001:
                # Re-exported / overwritten file -> clear stale analysis and re-analyze!
                existing.file_size = st.st_size
                existing.file_mtime = st.st_mtime
                existing.analysis = None
                existing.analyzing = True
                existing.error = ""
                self.analysis_worker.enqueue(np_, st.st_size, st.st_mtime_ns)
                changed = True

        if changed:
            self.automix.library_lookup = self.library
            self.library_panel.set_tracks(list(self.library.values()))
            self.library_panel.set_analysis_progress(self.analysis_worker.pending_count, len(self.library))

    def _active_watch_folders(self) -> List[str]:
        """Return deduplicated list of valid folders to watch/rescan (watched_folder + default_media_dir)."""
        folders: List[str] = []
        seen = set()
        for cand in (self.watched_folder, self.default_media_dir):
            if cand and os.path.isdir(cand):
                nc = _norm_path(cand)
                if nc not in seen:
                    seen.add(nc)
                    folders.append(os.path.abspath(cand))
        return folders

    def _sync_fs_watcher(self) -> None:
        """Keep QFileSystemWatcher synced to active library directories for instant file-drop detection."""
        existing = self._fs_watcher.directories()
        if existing:
            self._fs_watcher.removePaths(existing)
        if not self._watch_enabled:
            return
        to_watch: List[str] = []
        seen = set()
        bases = self._active_watch_folders()
        # Add base roots first so top-level watched directories are always included under the 64-dir cap
        for base in bases:
            nb = _norm_path(base)
            if nb not in seen and len(to_watch) < 64:
                seen.add(nb)
                to_watch.append(base)
        for base in bases:
            if len(to_watch) >= 64:
                break
            for root, dirs, _files in os.walk(base):
                dirs[:] = sorted([d for d in dirs if not d.startswith(".")])
                nc = _norm_path(root)
                if nc not in seen:
                    seen.add(nc)
                    to_watch.append(root)
                if len(to_watch) >= 64:
                    break
        if to_watch:
            self._fs_watcher.addPaths(to_watch)

    def _on_fs_directory_changed(self, _path: str) -> None:
        if self._watch_enabled:
            self._fs_debounce.start()

    def _on_watch_toggled(self, enabled: bool) -> None:
        self._watch_enabled = enabled
        self.settings.setValue("watch_enabled", "true" if enabled else "false")
        self.settings.sync()
        self._sync_fs_watcher()
        folders = self._active_watch_folders()
        if enabled and not folders:
            self.ai_panel.append_log(
                "Watcher",
                "Click 'Open Folder' or 'Default Path…' to pick your music folder to watch.",
                "#FFEA00",
            )
        elif enabled:
            self._status_bar_msg(f"Auto-Watching audio files in: {', '.join(folders)}")
            self._scan_watched_folder()

    def _on_refresh_library(self) -> None:
        folders = self._active_watch_folders()
        if not folders:
            self._status_bar_msg("No library folder set yet — click 'Open Folder' or 'Default Path…'.")
            return
        self._manual_refresh_pending = True
        self._status_bar_msg(f"Refreshing library ({', '.join(os.path.basename(f) or f for f in folders)})…")
        self._scan_watched_folder(force=True)

    def _scan_watched_folder(self, force: bool = False) -> None:
        if not force and not self._watch_enabled:
            return
        if self._watch_scan_busy:
            self._watch_rescan_queued = True
            if force:
                self._watch_rescan_force = True
            return
        folders = self._active_watch_folders()
        if not folders and not self.library:
            return
        self._watch_scan_busy = True
        lib_sigs = {k: (info.path, info.file_size, info.file_mtime) for k, info in self.library.items()}
        runnable = _WatchScanRunnable(folders, lib_sigs, self._pending_watch, immediate=force)
        runnable.signals.scanDone.connect(self._on_watch_scan_done)
        self._pool.start(runnable)

    def _on_watch_scan_done(
        self,
        ready_files: List[str],
        missing: List[str],
        updated_pending: dict,
        discovered_dirs: List[str],
    ) -> None:
        self._watch_scan_busy = False
        was_manual = self._manual_refresh_pending
        self._manual_refresh_pending = False
        self._pending_watch = updated_pending

        if missing:
            for k in missing:
                self.library.pop(k, None)
                self.analysis_worker.forget(k)
            self.automix.library_lookup = self.library
            self.library_panel.set_tracks(list(self.library.values()))
            self.library_panel.set_analysis_progress(self.analysis_worker.pending_count, len(self.library))

        # Keep QFileSystemWatcher synced if new subdirectories were created or deleted
        if self._watch_enabled:
            cur_watched = {_norm_path(d) for d in self._fs_watcher.directories()}
            new_watched = {_norm_path(d) for d in discovered_dirs}
            if new_watched != cur_watched:
                self._sync_fs_watcher()

        if ready_files:
            self.add_audio_files(ready_files)
            self._status_bar_msg(f"Library updated: +{len(ready_files)} new audio file(s) ({len(self.library)} total)")
            self.ai_panel.append_log(
                "Auto-Watch",
                f"Imported {len(ready_files)} newly finished audio file(s) from watched folder!",
                "#00D4FF",
            )
        elif was_manual:
            self._status_bar_msg(f"Library is up to date ({len(self.library)} tracks).")

        if self._watch_rescan_queued:
            queued_force = self._watch_rescan_force
            self._watch_rescan_queued = False
            self._watch_rescan_force = False
            self._scan_watched_folder(force=queued_force)

    def _on_generate_demo(self) -> None:
        if self._demo_worker is not None and self._demo_worker.isRunning():
            self._demo_worker.request_cancel()
            self.library_panel.demo_btn.setEnabled(False)
            self.library_panel.demo_btn.setText("Cancelling…")
            self._status_bar_msg("Cancelling WAV generation…")
            return
        saved_model_dir = str(self.settings.value("yue2_model_dir", "") or "")
        dlg = GenerateWavsDialog(
            default_dir=self.get_media_output_dir(),
            default_model_dir=saved_model_dir,
            parent=self,
        )
        try:
            if dlg.exec() != dlg.DialogCode.Accepted:
                return
            params = dlg.get_params()
        finally:
            dlg.deleteLater()
        if params.get("model_dir"):
            self.settings.setValue("yue2_model_dir", params["model_dir"])
        dur_s = int(params["duration_sec"])
        is_yue2 = params.get("engine") == "yue2"
        if is_yue2:
            self.library_panel.demo_btn.setEnabled(True)
            self.library_panel.demo_btn.setText("Cancel Gen (0%)")
            self.library_panel.demo_btn.setToolTip("Click to cancel the active YuE2-3B neural generation")
            self._status_bar_msg(
                f"YuE2-3B generating {params['count']} {params['genre']} WAV track(s) ({dur_s // 60}:{dur_s % 60:02d})…"
            )
            self.ai_panel.append_log(
                "YuE2-3B AI",
                f"Starting local YuE2-3B generation: {params['count']}x {params['genre']} "
                f"({dur_s // 60}:{dur_s % 60:02d}, {params.get('ode_steps', 12)} ODE steps). "
                f"Live playback continues uninterrupted.",
                "#00D4FF",
            )
        else:
            self.library_panel.demo_btn.setEnabled(False)
            self.library_panel.demo_btn.setText("Generating…")
            self._status_bar_msg(
                f"Generating {params['count']} {params['genre']} WAV track(s) ({dur_s // 60}:{dur_s % 60:02d})…"
            )
        w = _WavGenWorker(params)
        self._demo_worker = w
        self._live_workers.append(w)
        w.progress.connect(self._on_demo_progress)
        w.finishedPaths.connect(self._on_demo_generated)
        w.cancelled.connect(self._on_demo_cancelled)
        w.failed.connect(self._on_demo_failed)
        w.finished.connect(lambda worker=w: self._retire_worker(worker))
        w.start()

    def _on_demo_progress(self, pct: float, detail: str) -> None:
        if self._demo_worker is not None and self._demo_worker.isRunning() and not self._demo_worker._cancel_flag:
            self.library_panel.demo_btn.setText(f"Cancel ({int(pct)}%)")
            self._status_bar_msg(f"YuE2-3B ({int(pct)}%): {detail}")

    def _reset_gen_button(self) -> None:
        self.library_panel.demo_btn.setEnabled(True)
        self.library_panel.demo_btn.setText("Generate WAVs…")
        self.library_panel.demo_btn.setToolTip(
            "Generate stereo WAV tracks with the YuE2-3B AI Neural Model or Fast Offline Synth"
        )

    def _on_demo_cancelled(self, paths: List[str], params: dict) -> None:
        self._reset_gen_button()
        if paths:
            self.add_audio_files(paths)
            self.ai_panel.append_log(
                "YuE2-3B AI",
                f"Generation cancelled. Kept {len(paths)} already-finished WAV track(s).",
                "#FFB74D",
            )
        else:
            self.ai_panel.append_log("YuE2-3B AI", "Generation cancelled.", "#FFB74D")
        self._status_bar_msg("WAV generation cancelled.")

    def _on_demo_generated(self, paths: List[str], params: dict) -> None:
        self._reset_gen_button()
        out_dir = params["output_dir"]
        if not self.watched_folder or not os.path.isdir(self.watched_folder):
            self.watched_folder = os.path.abspath(out_dir)
            self.library_panel.set_watched_folder_label(self.watched_folder)
            self._sync_fs_watcher()
        self.add_audio_files(paths)

        # NEVER interrupt playing or already-loaded decks — only auto-load into completely empty idle decks!
        loaded_decks: List[str] = []
        if params.get("auto_load", True) and paths:
            p_idx = 0
            for deck_id in ("A", "B"):
                d = self.mixer.get_deck(deck_id)
                if not d.playing and not d.is_loaded and p_idx < len(paths):
                    self.load_track_async(deck_id, paths[p_idx])
                    loaded_decks.append(deck_id)
                    p_idx += 1

        if params.get("add_to_queue", False):
            for p in paths:
                self._on_add_to_queue(p)

        dur_s = int(params["duration_sec"])
        engine_lbl = "YuE2-3B AI" if params.get("engine") == "yue2" else "WAV Generator"
        extra = f" Loaded empty Deck {' & '.join(loaded_decks)}." if loaded_decks else " Active decks untouched."
        q_txt = " Added to AI Queue." if params.get("add_to_queue", False) else ""
        self.ai_panel.append_log(
            engine_lbl,
            f"Generated {len(paths)} {params['genre']} WAV track(s) (~{dur_s // 60}:{dur_s % 60:02d} each) in "
            f"{os.path.basename(out_dir)}/.{extra}{q_txt}",
            "#00E676",
        )
        self._status_bar_msg(f"{engine_lbl}: {len(paths)} WAV track(s) ready.")

    def _on_demo_failed(self, err: str) -> None:
        self._reset_gen_button()
        self._status_bar_msg(f"WAV generation failed: {err}")
        self.ai_panel.append_log("WAV Generator Error", err, "#FF3D57")

    def _on_analysis_finished(self, norm_path: str, analysis: TrackAnalysis) -> None:
        info = self.library.get(norm_path)
        if info is not None:
            info.analysis = analysis
            info.analyzing = False
            info.error = ""
            for deck, panel in [(self.mixer.deck_a, self.deck_a_panel), (self.mixer.deck_b, self.deck_b_panel)]:
                if deck.track and _norm_path(deck.track.path) == norm_path:
                    deck.track.analysis = analysis
                    deck.apply_analysis_cues()
                    panel.notify_track_loaded()
            # In-place single-row update (no O(N^2) rebuild or scroll jump!)
            self.library_panel.update_single_track(info)
        self.library_panel.set_analysis_progress(self.analysis_worker.pending_count, len(self.library))

    def _on_analysis_failed(self, norm_path: str, err: str) -> None:
        info = self.library.get(norm_path)
        if info is not None:
            info.analyzing = False
            info.error = err
            for deck, panel in [(self.mixer.deck_a, self.deck_a_panel), (self.mixer.deck_b, self.deck_b_panel)]:
                if deck.track and _norm_path(deck.track.path) == norm_path:
                    deck.track.error = err
                    panel.notify_track_loaded()
            self.library_panel.update_single_track(info)
        self.library_panel.set_analysis_progress(self.analysis_worker.pending_count, len(self.library))

    def _resolve_auto_deck_id(self) -> str:
        """Choose the best deck for an AUTO load without clobbering the currently audible deck."""
        da, db = self.mixer.deck_a, self.mixer.deck_b
        if not da.playing and (not da.is_loaded or db.playing):
            return "A"
        if not db.playing:
            return "B"
        ga, gb = self.mixer.crossfader_gains()
        level_a = da.fader * ga
        level_b = db.fader * gb
        return "B" if level_a >= level_b else "A"

    def _on_library_load_deck(self, deck_id: str, path: str) -> None:
        is_auto = deck_id.upper() == "AUTO"
        resolved_deck = self._resolve_auto_deck_id() if is_auto else deck_id.upper()

        np_ = _norm_path(path)
        if not os.path.isfile(np_):
            return
        if np_ not in self.library:
            self.add_audio_files([path])
        info = self.library.get(np_)

        # When Auto-Mix is active, keep queue + preloaded deck coherent and never clobber a live deck silently.
        if self.automix.enabled and info is not None and not info.error:
            meta = f"{info.analysis.bpm:.0f} BPM · {info.analysis.camelot}" if info.analysis else ""
            item = AutoMixItem(
                track_path=info.path,
                title=info.title,
                style=self.automix.default_style,
                bars=self.automix.default_bars,
                notes=f"Next → Deck {resolved_deck}" + (f" · {meta}" if meta else ""),
            )
            if self.automix.in_transition:
                if is_auto:
                    # Mid-transition AUTO double-click: queue next in line without interrupting either playing deck!
                    item.notes = "Next in line" + (f" · {meta}" if meta else "")
                    self.automix.insert_next(item, target_deck_id=None)
                    self._refresh_queue_ui()
                    self.ai_panel.append_log(
                        "Auto-DJ",
                        f"Queued '{info.title}' next in line (active transition continues uninterrupted).",
                        "#00D4FF",
                    )
                    return
                # Explicit drop/load onto a playing deck during a transition -> disengage Auto-Mix for manual takeover
                if self.mixer.get_deck(resolved_deck).playing:
                    self.automix.stop()
                    self.ai_panel.set_automix_checked(False)
                    self.ai_panel.append_log(
                        "Auto-DJ",
                        f"Manual load onto live Deck {resolved_deck} — disengaged Auto-Mix.",
                        "#FFB74D",
                    )
                else:
                    self.automix.insert_next(item, target_deck_id=resolved_deck)
                    self._refresh_queue_ui()
            else:
                target_deck = self.mixer.get_deck(resolved_deck)
                other_deck = self.mixer.get_deck("B" if resolved_deck == "A" else "A")
                if target_deck.playing:
                    # Explicit load onto the active playing deck -> disengage Auto-Mix cleanly
                    self.automix.stop()
                    self.ai_panel.set_automix_checked(False)
                    self.ai_panel.append_log(
                        "Auto-DJ",
                        f"Manual load onto playing Deck {resolved_deck} — disengaged Auto-Mix.",
                        "#FFB74D",
                    )
                else:
                    same_as_other = bool(
                        other_deck.is_loaded
                        and other_deck.track is not None
                        and _norm_path(other_deck.track.path) == np_
                    )
                    if not same_as_other:
                        self.automix.insert_next(item, target_deck_id=resolved_deck)
                        self._refresh_queue_ui()
                        self.ai_panel.append_log(
                            "Auto-DJ",
                            f"Inserted '{info.title}' next in line (AI Queue #1) and loaded onto Deck {resolved_deck}.",
                            "#00D4FF",
                        )

        self.load_track_async(resolved_deck, path)

    def load_track_async(self, deck_id: str, path: str) -> None:
        """Non-blocking WAV decode/resample on background QThreadPool."""
        deck_id = deck_id.upper()
        np_ = _norm_path(path)
        if not os.path.isfile(np_):
            return
        if np_ not in self.library:
            self.add_audio_files([path])
        info = self.library.get(np_)
        if info is None:
            return
        need_preview = info.analysis is None
        if need_preview:
            self.analysis_worker.prioritize(np_)
        self._deck_load_seq[deck_id] += 1
        req_id = self._deck_load_seq[deck_id]

        panel = self.deck_a_panel if deck_id == "A" else self.deck_b_panel
        panel.set_loading_state(info.title)
        self._status_bar_msg(f"Loading '{info.title}' → Deck {deck_id}…")

        runnable = _DeckLoadRunnable(deck_id, info.path, req_id, need_preview_wf=need_preview)
        runnable.signals.loaded.connect(self._on_deck_audio_loaded)
        runnable.signals.failed.connect(self._on_deck_audio_failed)
        self._pool.start(runnable)

    def _on_deck_audio_loaded(self, deck_id: str, norm_path: str, audio, preview_wf, req_id: int) -> None:
        # Discard stale load if user dropped another track or sync fallback already loaded this deck
        if req_id != self._deck_load_seq.get(deck_id):
            return
        panel = self.deck_a_panel if deck_id == "A" else self.deck_b_panel
        info = self.library.get(norm_path)
        if info is None:
            panel.restore_track_title()
            return
        deck = self.mixer.get_deck(deck_id)
        saved_cues = self._get_saved_cues_for(info.path)
        deck.load_audio(info, audio, saved_cues=saved_cues)
        panel.notify_track_loaded(preview_wf=preview_wf if info.analysis is None else None)
        self._update_library_deck_highlights()
        self._status_bar_msg(f"Loaded '{info.title}' → Deck {deck_id}")

    def _on_deck_audio_failed(self, deck_id: str, path: str, err: str, req_id: int) -> None:
        if req_id != self._deck_load_seq.get(deck_id):
            return
        np_ = _norm_path(path)
        if self.automix._preloaded_for == (deck_id.upper(), np_):
            self.automix._preloaded_for = None
        panel = self.deck_a_panel if deck_id == "A" else self.deck_b_panel
        panel.restore_track_title()  # Restore previous deck title without clearing existing waveform preview!
        self._status_bar_msg(f"Failed loading {os.path.basename(path)} → Deck {deck_id}: {err}")
        self.ai_panel.append_log("Loader", f"Could not load {os.path.basename(path)}: {err}", "#FF3D57")

    def _load_track_sync_fallback(self, deck_id: str, path: str) -> bool:
        """Fallback load when Auto-Mix triggers immediately before pre-load completed."""
        deck_id = deck_id.upper()
        # Invalidate any in-flight async preload for this deck so it can NEVER clobber the live deck!
        self._deck_load_seq[deck_id] = self._deck_load_seq.get(deck_id, 0) + 1
        np_ = _norm_path(path)
        if not os.path.isfile(np_):
            return False
        if np_ not in self.library:
            self.add_audio_files([path])
        info = self.library.get(np_)
        if info is None:
            return False
        try:
            audio = load_audio_file_stereo(info.path)
        except Exception as exc:
            self._status_bar_msg(f"Error loading {info.title}: {exc}")
            return False
        deck = self.mixer.get_deck(deck_id)
        deck.load_audio(info, audio, saved_cues=self._get_saved_cues_for(info.path))
        panel = self.deck_a_panel if deck_id == "A" else self.deck_b_panel
        preview_wf = None
        if info.analysis is None:
            self.analysis_worker.prioritize(np_)
            preview_wf = _build_instant_preview_waveform(audio)
        panel.notify_track_loaded(preview_wf=preview_wf)
        self._update_library_deck_highlights()
        return True

    def _update_library_deck_highlights(self) -> None:
        pa = self.mixer.deck_a.track.path if self.mixer.deck_a.track else ""
        pb = self.mixer.deck_b.track.path if self.mixer.deck_b.track else ""
        self._last_deck_paths = (pa, pb)
        self.library_panel.set_loaded_decks(pa, pb)

    def _queue_signature(self) -> Tuple:
        return tuple((it.track_path, it.style, it.bars, it.notes) for it in self.automix.queue)

    def _refresh_queue_ui(self) -> None:
        self._last_queue_sig = self._queue_signature()
        self.ai_panel.set_queue_items(self.automix.queue)

    # ------------------------------------------------------------------
    # WAV Recording
    # ------------------------------------------------------------------
    def _on_rec_toggled(self, checked: bool) -> None:
        if checked:
            try:
                out_path = self.mixer.recorder.start(self.recordings_dir, fs=self.mixer.fs)
            except OSError as exc:
                self.rec_btn.blockSignals(True)
                self.rec_btn.setChecked(False)
                self.rec_btn.setText("● REC WAV")
                self.rec_btn.blockSignals(False)
                self._status_bar_msg(f"Recording failed: {exc}")
                self.ai_panel.append_log("Recorder Error", f"Could not start recording: {exc}", "#FF3D57")
                return
            self._status_bar_msg(f"Recording live master mix → {out_path}")
            self.ai_panel.append_log("Recorder", f"Recording live mix to {os.path.basename(out_path)}", "#FF3D57")
        else:
            out_path = self.mixer.recorder.stop()
            self.rec_btn.setText("● REC WAV")
            self._status_bar_msg(f"Saved recorded mix: {out_path}")
            self.ai_panel.append_log("Recorder", f"Saved 24-bit WAV mix → {out_path}", "#00E676")

    # ------------------------------------------------------------------
    # AI Auto-Mix, Queue Reordering & Copilot Handlers
    # ------------------------------------------------------------------
    def _on_automix_log(self, msg: str) -> None:
        self.ai_panel.append_log("Auto-DJ", msg, "#B36BFF")

    def _on_manual_takeover(self) -> None:
        if self.automix.in_transition:
            self.automix.stop()
            self.ai_panel.set_automix_checked(False)
            self._status_bar_msg("Manual Takeover — AI Auto-Mix disengaged.")

    def _on_add_to_queue(self, path: str) -> None:
        info = self.library.get(_norm_path(path))
        if info is None or info.error:
            return
        note = f"{info.analysis.bpm:.0f} BPM · {info.analysis.camelot}" if info.analysis else ""
        self.automix.add_to_queue(
            AutoMixItem(
                track_path=info.path,
                title=info.title,
                style=self.automix.default_style,
                bars=self.automix.default_bars,
                notes=note,
            )
        )
        self._refresh_queue_ui()

    def _on_files_dropped_to_queue(self, paths: List[str]) -> None:
        self.add_audio_files(paths)
        for p in paths:
            self._on_add_to_queue(p)

    def _on_toggle_automix(self, checked: bool) -> None:
        if checked:
            if not self.automix.queue and self.library:
                self._on_build_set("minimal_flow")
            self.automix.start()
            self.ai_panel.set_automix_checked(self.automix.enabled)
        else:
            self.automix.stop()
            self.ai_panel.set_automix_checked(False)
        self._refresh_queue_ui()

    def _on_mix_now(self, style: str, bars: int) -> None:
        self.automix.trigger_transition_now(style_override=style, bars_override=bars)
        self._refresh_queue_ui()

    def _on_build_set(self, arc: str) -> None:
        tracks = [t for t in self.library.values() if not t.error]
        if not tracks:
            self.ai_panel.append_log("Auto-DJ", "Load audio tracks or click 'Generate WAVs…' first.", "#FFEA00")
            return

        # Anchor set ordering on currently playing track (or paused loaded deck if nothing is playing)
        playing_path: Optional[str] = None
        if self.mixer.deck_a.playing and self.mixer.deck_a.track:
            playing_path = self.mixer.deck_a.track.path
        elif self.mixer.deck_b.playing and self.mixer.deck_b.track:
            playing_path = self.mixer.deck_b.track.path
        elif self.mixer.deck_a.is_loaded and self.mixer.deck_a.track:
            playing_path = self.mixer.deck_a.track.path
        elif self.mixer.deck_b.is_loaded and self.mixer.deck_b.track:
            playing_path = self.mixer.deck_b.track.path

        ordered = order_tracks_for_set(tracks, arc=arc, start_track_path=playing_path)
        if playing_path and len(ordered) > 1 and _norm_path(ordered[0].path) == _norm_path(playing_path):
            ordered = ordered[1:] + [ordered[0]] if self.automix.loop_queue else ordered[1:]

        items: List[AutoMixItem] = []
        style = "smart_auto" if self.automix.default_style == "smart_auto" else (
            "minimal_blend" if arc == "minimal_flow" else self.automix.default_style
        )
        for t in ordered:
            an = t.analysis
            note = f"{an.bpm:.0f} BPM · {an.camelot} ({an.key_name}) · E{an.energy:.1f}" if an else ""
            items.append(
                AutoMixItem(
                    track_path=t.path,
                    title=t.title,
                    style=style,
                    bars=self.automix.default_bars,
                    notes=note,
                )
            )
        self.automix.set_queue(items)
        self._refresh_queue_ui()
        self.ai_panel.append_log(
            "Auto-DJ",
            f"Built {len(items)}-track '{arc.replace('_', ' ').title()}' harmonic queue.",
            "#00E676",
        )

    def _on_clear_queue(self) -> None:
        self.automix.clear_queue()
        self._refresh_queue_ui()

    def _on_remove_queue_index(self, idx: int) -> None:
        if 0 <= idx < len(self.automix.queue):
            self.automix.queue.pop(idx)
            self._refresh_queue_ui()

    def _on_move_queue_item(self, from_idx: int, to_idx: int) -> None:
        q = self.automix.queue
        if 0 <= from_idx < len(q) and 0 <= to_idx < len(q):
            item = q.pop(from_idx)
            q.insert(to_idx, item)
            self._refresh_queue_ui()

    def _on_edit_queue_item(self, idx: int, style: str, bars: int) -> None:
        if 0 <= idx < len(self.automix.queue):
            self.automix.queue[idx].style = style
            self.automix.queue[idx].bars = bars
            self._refresh_queue_ui()

    def _on_style_defaults(self, style: str, bars: int) -> None:
        self.automix.default_style = style
        self.automix.default_bars = bars

    def _on_store_preview_ready(self, deck_id: str, path: str) -> None:
        self.add_audio_files([path])
        is_auto = deck_id.upper() == "AUTO"
        if is_auto and self.automix.in_transition:
            self._status_bar_msg("Active transition in progress — use 'Preview → A' or 'Preview → B' to override.")
            self.ai_panel.append_log(
                "Store Preview",
                f"Downloaded '{os.path.basename(path)}' to Library (active Auto-Mix transition left untouched).",
                "#FFB74D",
            )
            return
        resolved = self._resolve_auto_deck_id() if is_auto else deck_id.upper()
        if self.automix.enabled and self.mixer.get_deck(resolved).playing:
            self.automix.stop()
            self.ai_panel.set_automix_checked(False)
        self.load_track_async(resolved, path)
        self.ai_panel.append_log(
            "Store Preview",
            f"Loaded official 30s preview '{os.path.basename(path)}' → Deck {resolved}.",
            "#00D4FF",
        )

    def _on_store_watch_folder(self, folder: str) -> None:
        self.load_folder(folder)
        self.library_panel.watch_btn.setChecked(True)
        self.left_tabs.setCurrentIndex(0)
        self.ai_panel.append_log(
            "Store Watcher",
            f"Now watching '{folder}' — any newly downloaded MP3/WAV/M4A/AIFF purchases will auto-import!",
            "#00E676",
        )

    def _on_ai_config_updated(self, cfg: AIProviderConfig) -> None:
        self.copilot.set_config(cfg)
        self._save_settings()
        self.ai_panel.set_provider_status(cfg, self.copilot.llm_enabled, self.copilot.status_label())
        self.ai_panel.append_log("AI Setup", f"Switched AI provider → {self.copilot.status_label()}", "#00E676")

    def _deck_summary(self, deck_id: str) -> str:
        d = self.mixer.get_deck(deck_id)
        if not d.is_loaded or not d.track:
            return "Empty"
        an = d.track.analysis
        key_s = f"{an.camelot}/{an.key_name}" if an else "?"
        state = "PLAYING" if d.playing else "PAUSED"
        return f"'{d.track.title}' [{state}, {d.effective_bpm:.1f} BPM, {key_s}, pos {d.position_sec:.0f}s/{d.duration_sec:.0f}s]"

    def _on_ai_prompt(self, prompt: str, use_gemini: bool) -> None:
        self.ai_panel.set_copilot_busy(True)
        active_id = "B" if (self.mixer.deck_b.playing and not self.mixer.deck_a.playing) else self.automix.active_deck_id
        worker = CopilotWorker(
            copilot=self.copilot,
            prompt=prompt,
            library=list(self.library.values()),
            deck_a_summary=self._deck_summary("A"),
            deck_b_summary=self._deck_summary("B"),
            master_bpm=self.mixer.master_bpm,
            active_deck_id=active_id,
            use_gemini=use_gemini,
        )
        worker.responseReady.connect(lambda resp, w=worker: self._on_copilot_response(resp, w))
        worker.finished.connect(lambda w=worker: self._retire_worker(w))
        self._live_workers.append(worker)
        worker.start()

    def _on_copilot_response(self, resp: DJCopilotResponse, _worker: CopilotWorker) -> None:
        self.ai_panel.set_copilot_busy(False)

        self.ai_panel.append_log("AI DJ", resp.reply, "#00E676")

        if resp.apply_queue and resp.set_plan:
            items, unmatched = resolve_plan_to_queue(resp.set_plan, list(self.library.values()))
            if items:
                self.automix.set_queue(items)
                self.ai_panel.set_queue_items(self.automix.queue)
            if unmatched:
                self.ai_panel.append_log(
                    "Queue",
                    f"Could not match {len(unmatched)} planned track(s): {', '.join(unmatched[:3])}",
                    "#FFEA00",
                )

        act = resp.live_action
        if act.action == "clear_queue":
            self._on_clear_queue()
        elif act.action == "start_automix":
            if act.style:
                self.automix.default_style = act.style
            if act.bars is not None:
                self.automix.default_bars = min([4, 8, 16, 32], key=lambda x: abs(x - int(act.bars)))
            self.ai_panel.sync_defaults(self.automix.default_style, self.automix.default_bars)
            self.automix.start()
            self.ai_panel.set_automix_checked(self.automix.enabled)
        elif act.action == "stop_automix":
            self.automix.stop()
            self.ai_panel.set_automix_checked(False)
        elif act.action == "transition_now":
            safe_bars = min([4, 8, 16, 32], key=lambda x: abs(x - int(act.bars))) if act.bars is not None else None
            self.automix.trigger_transition_now(style_override=act.style, bars_override=safe_bars)
        elif act.action == "set_bpm" and act.value is not None and math.isfinite(float(act.value)):
            clamped_bpm = max(75.0, min(175.0, float(act.value)))
            self.mixer.master_bpm = clamped_bpm
            if self.mixer.deck_a.is_loaded:
                self.mixer.deck_a.set_target_bpm(clamped_bpm)
            if self.mixer.deck_b.is_loaded:
                self.mixer.deck_b.set_target_bpm(clamped_bpm)
        elif act.action == "sync_decks":
            self._sync_non_master_deck()
        elif act.action == "kill_bass":
            if act.target_deck in ("A", "BOTH"):
                self.mixer.deck_a.kill_low = not self.mixer.deck_a.kill_low
            if act.target_deck in ("B", "BOTH"):
                self.mixer.deck_b.kill_low = not self.mixer.deck_b.kill_low
        elif act.action == "reset_eq":
            targets = []
            if act.target_deck in ("A", "BOTH"):
                targets.append(self.mixer.deck_a)
            if act.target_deck in ("B", "BOTH"):
                targets.append(self.mixer.deck_b)
            for d in targets:
                d.eq_low = d.eq_mid = d.eq_high = d.filter_val = 0.0
                d.kill_low = d.kill_mid = d.kill_high = False
        elif act.action == "enable_fx":
            fx = self.mixer.fx1 if act.target_deck != "B" else self.mixer.fx2
            if act.fx_type:
                fx.fx_type = act.fx_type
            raw_dw = float(act.value) if (act.value is not None and math.isfinite(float(act.value))) else 0.45
            fx.dry_wet = max(0.0, min(1.0, raw_dw))
            fx.assign_a = act.target_deck in ("A", "BOTH")
            fx.assign_b = act.target_deck in ("B", "BOTH")
            fx.enabled = True
        elif act.action == "clear_fx":
            if act.target_deck == "A":
                if self.mixer.fx1.assign_a:
                    self.mixer.fx1.enabled = False
                if self.mixer.fx2.assign_a:
                    self.mixer.fx2.enabled = False
            elif act.target_deck == "B":
                if self.mixer.fx1.assign_b:
                    self.mixer.fx1.enabled = False
                if self.mixer.fx2.assign_b:
                    self.mixer.fx2.enabled = False
            else:
                self.mixer.fx1.enabled = False
                self.mixer.fx2.enabled = False

        self._refresh_queue_ui()

    # ------------------------------------------------------------------
    # 30 Hz Monotonic Main Control & Refresh Loop
    # ------------------------------------------------------------------
    def _open_midi_manager(self) -> None:
        dlg = MidiManagerDialog(self.midi_mgr, parent=self)
        try:
            dlg.exec()
            # Update preferred MIDI device names only after explicit user interaction in MIDI Setup
            if self.midi_mgr.midi_in.is_open:
                self._preferred_midi_in = self.midi_mgr.midi_in.device_name
                self._preferred_midi_out = self.midi_mgr.midi_out.device_name if self.midi_mgr.midi_out.is_open else ""
            elif dlg.in_combo.currentData() is not None:
                # User explicitly clicked Disconnect while controller is plugged in
                self._preferred_midi_in = ""
                self._preferred_midi_out = ""
        finally:
            dlg.deleteLater()
        self._last_midi_open = self.midi_mgr.midi_in.is_open
        self._update_midi_button()
        if not self._ephemeral:
            self._save_settings()

    def _on_midi_pulse(self, _line: str) -> None:
        if self._midi_flash_ticks == 0:
            self.midi_btn.setStyleSheet("border-color: #00D4FF; color: #00D4FF; font-weight: 800;")
        self._midi_flash_ticks = 4

    def _update_midi_button(self) -> None:
        if self.midi_mgr.midi_in.is_open:
            self.midi_btn.setText("● MIDI")
            self.midi_btn.setStyleSheet("border-color: #00E676; color: #A7FFDA; font-weight: 800;")
            self.midi_btn.setToolTip(f"Connected MIDI: {self.midi_mgr.midi_in.device_name} (Click to configure)")
        else:
            self.midi_btn.setText("MIDI")
            self.midi_btn.setStyleSheet("")
            self.midi_btn.setToolTip("Connect Pioneer DDJ-FLX10 / Numark / Denon / Traktor USB-MIDI Controller & MIDI Learn")

    def _on_tick(self) -> None:
        now = time.monotonic()
        dt = now - self._last_tick_time
        self._last_tick_time = now
        self._tick_counter += 1

        if self._tick_counter % 3 == 0:
            self.midi_mgr.sync_leds()
        midi_open = self.midi_mgr.midi_in.is_open
        if midi_open != self._last_midi_open:
            self._last_midi_open = midi_open
            self._midi_flash_ticks = 0
            self._update_midi_button()
        if self._midi_flash_ticks > 0:
            self._midi_flash_ticks -= 1
            if self._midi_flash_ticks == 0:
                self._update_midi_button()

        was_trans = self.automix.in_transition
        self.automix.tick(dt)
        q_sig = self._queue_signature()
        cur_deck_paths = (
            self.mixer.deck_a.track.path if self.mixer.deck_a.track else "",
            self.mixer.deck_b.track.path if self.mixer.deck_b.track else "",
        )
        if was_trans != self.automix.in_transition or q_sig != self._last_queue_sig:
            self._last_queue_sig = q_sig
            self.ai_panel.set_queue_items(self.automix.queue)
        if was_trans != self.automix.in_transition or cur_deck_paths != self._last_deck_paths:
            self._update_library_deck_highlights()

        self.deck_a_panel.refresh_ui()
        self.deck_b_panel.refresh_ui()
        self.mixer_panel.refresh_ui(
            ai_active=self.automix.enabled,
            in_transition=self.automix.in_transition,
        )

        # Keep Auto-Mix button & Master Volume slider synced with internal disarms / MIDI hardware changes
        if self.ai_panel.automix_btn.isChecked() != self.automix.enabled:
            self.ai_panel.set_automix_checked(self.automix.enabled)
        if not self.master_vol_slider.isSliderDown():
            mv_pct = max(0, min(120, int(round(self.mixer.master_volume * 100))))
            if self.master_vol_slider.value() != mv_pct:
                self.master_vol_slider.blockSignals(True)
                self.master_vol_slider.setValue(mv_pct)
                self.master_vol_slider.blockSignals(False)
                self.master_vol_lbl.setText(f"{mv_pct}%")

        bpm_txt = f"MASTER  {self.mixer.master_bpm:05.1f} BPM"
        if bpm_txt != self._last_master_bpm_str:
            self._last_master_bpm_str = bpm_txt
            self.master_bpm_lbl.setText(bpm_txt)

        if self.automix.in_transition and self.automix.current_item:
            raw_st = self.automix.active_plan.style if self.automix.active_plan else self.automix.current_item.style
            st = raw_st.replace("_", " ").title()
            pct = int(self.automix.transition_progress * 100)
            self.ai_panel.set_transition_status(
                True,
                self.automix.transition_progress,
                f"Deck {self.automix.out_deck_id} → {self.automix.in_deck_id} · {st} {pct}%",
            )
        else:
            secs = self.automix.seconds_until_next_mix()
            nxt_item = self.automix.next_playable_item()
            if secs is not None and nxt_item is not None:
                nxt = nxt_item.title[:24]
                m, s = int(secs // 60), int(secs % 60)
                self.ai_panel.set_transition_status(False, 0.0, f"Armed · Next '{nxt}' in {m:02d}:{s:02d}")
            else:
                self.ai_panel.set_transition_status(False, 0.0)

        # Sync REC button state & surface writer errors if recorder stopped unexpectedly
        if self.mixer.recorder.recording:
            rec_sec = self.mixer.recorder.frames_written / float(self.mixer.fs)
            r_str = f"● {int(rec_sec // 60):02d}:{int(rec_sec % 60):02d}"
            if r_str != self._last_rec_str:
                self._last_rec_str = r_str
                self.rec_btn.setText(r_str)
        elif self.rec_btn.isChecked():
            self.rec_btn.blockSignals(True)
            self.rec_btn.setChecked(False)
            self.rec_btn.setText("● REC WAV")
            self.rec_btn.blockSignals(False)
            if self.mixer.recorder.last_error:
                self.ai_panel.append_log("Recorder Error", self.mixer.recorder.last_error, "#FF3D57")

    def closeEvent(self, event) -> None:
        if not self._ephemeral:
            self._save_settings()
        self._ui_timer.stop()
        self._watch_timer.stop()
        self._fs_debounce.stop()
        watched_dirs = self._fs_watcher.directories()
        if watched_dirs:
            self._fs_watcher.removePaths(watched_dirs)
        self.midi_mgr.disconnect_all()
        self.mixer.stop()
        self.analysis_worker.stop_worker()
        self.store_panel.stop_workers()
        for w in list(self._live_workers):
            if isinstance(w, _WavGenWorker) and w.isRunning():
                w.request_cancel()
                if not w.wait(3000):
                    w.force_kill()
                    w.wait(2000)
            elif w.isRunning():
                w.wait(2500)
        self._pool.waitForDone(2500)
        if self._ephemeral_dir and os.path.isdir(self._ephemeral_dir):
            shutil.rmtree(self._ephemeral_dir, ignore_errors=True)
        super().closeEvent(event)
