"""Native Windows WinMM USB-MIDI Input & Output driver using built-in ctypes (zero C++ dependencies).

Supports:
- Low-latency OS-level MIDI Input callbacks (Note On/Off, 7-bit CC, 14-bit MSB+LSB CC, Relative Jog Encoders)
- MIDI Output Short Messages for controller LED feedback (Play, Cue, Sync, Hot Cues, Loop, PFL)
- Hot-plug device enumeration on Windows 10/11
"""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import sys
import threading
from typing import Callable, List, Optional, Tuple


MIM_CLOSE = 0x3C2
MIM_DATA = 0x3C3
CALLBACK_FUNCTION = 0x00030000
MAXPNAMELEN = 32
MMSYSERR_INVALHANDLE = 5
MMSYSERR_NODRIVER = 6


class MIDIINCAPSW(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("dwSupport", wintypes.DWORD),
    ]


class MIDIOUTCAPSW(ctypes.Structure):
    _pack_ = 1
    _fields_ = [
        ("wMid", wintypes.WORD),
        ("wPid", wintypes.WORD),
        ("vDriverVersion", wintypes.UINT),
        ("szPname", wintypes.WCHAR * MAXPNAMELEN),
        ("wTechnology", wintypes.WORD),
        ("wVoices", wintypes.WORD),
        ("wNotes", wintypes.WORD),
        ("wChannelMask", wintypes.WORD),
        ("dwSupport", wintypes.DWORD),
    ]


_MIDI_IN_PROC = ctypes.WINFUNCTYPE(
    None,
    wintypes.HANDLE,
    wintypes.UINT,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
) if sys.platform == "win32" else None


_WINMM_DLL = None


def _get_winmm():
    global _WINMM_DLL
    if sys.platform != "win32":
        return None
    if _WINMM_DLL is not None:
        return _WINMM_DLL
    winmm = ctypes.WinDLL("winmm")
    winmm.midiInGetNumDevs.argtypes = []
    winmm.midiInGetNumDevs.restype = wintypes.UINT
    winmm.midiOutGetNumDevs.argtypes = []
    winmm.midiOutGetNumDevs.restype = wintypes.UINT
    winmm.midiInGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(MIDIINCAPSW), wintypes.UINT]
    winmm.midiInGetDevCapsW.restype = wintypes.UINT
    winmm.midiOutGetDevCapsW.argtypes = [ctypes.c_size_t, ctypes.POINTER(MIDIOUTCAPSW), wintypes.UINT]
    winmm.midiOutGetDevCapsW.restype = wintypes.UINT
    winmm.midiInOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.c_size_t,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    winmm.midiInOpen.restype = wintypes.UINT
    winmm.midiInStart.argtypes = [wintypes.HANDLE]
    winmm.midiInStart.restype = wintypes.UINT
    winmm.midiInStop.argtypes = [wintypes.HANDLE]
    winmm.midiInStop.restype = wintypes.UINT
    winmm.midiInReset.argtypes = [wintypes.HANDLE]
    winmm.midiInReset.restype = wintypes.UINT
    winmm.midiInClose.argtypes = [wintypes.HANDLE]
    winmm.midiInClose.restype = wintypes.UINT
    winmm.midiOutOpen.argtypes = [
        ctypes.POINTER(wintypes.HANDLE),
        wintypes.UINT,
        ctypes.c_size_t,
        ctypes.c_size_t,
        wintypes.DWORD,
    ]
    winmm.midiOutOpen.restype = wintypes.UINT
    winmm.midiOutShortMsg.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    winmm.midiOutShortMsg.restype = wintypes.UINT
    winmm.midiOutReset.argtypes = [wintypes.HANDLE]
    winmm.midiOutReset.restype = wintypes.UINT
    winmm.midiOutClose.argtypes = [wintypes.HANDLE]
    winmm.midiOutClose.restype = wintypes.UINT
    _WINMM_DLL = winmm
    return winmm


def list_midi_inputs() -> List[Tuple[int, str]]:
    """Return [(device_id, device_name), ...] for all connected Windows MIDI Input devices."""
    winmm = _get_winmm()
    if winmm is None:
        return []
    count = int(winmm.midiInGetNumDevs())
    devices: List[Tuple[int, str]] = []
    caps = MIDIINCAPSW()
    for idx in range(count):
        if winmm.midiInGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            devices.append((idx, str(caps.szPname).strip()))
    return devices


def list_midi_outputs() -> List[Tuple[int, str]]:
    """Return [(device_id, device_name), ...] for all connected Windows MIDI Output devices (for LEDs)."""
    winmm = _get_winmm()
    if winmm is None:
        return []
    count = int(winmm.midiOutGetNumDevs())
    devices: List[Tuple[int, str]] = []
    caps = MIDIOUTCAPSW()
    for idx in range(count):
        if winmm.midiOutGetDevCapsW(idx, ctypes.byref(caps), ctypes.sizeof(caps)) == 0:
            devices.append((idx, str(caps.szPname).strip()))
    return devices


class WinMMMidiIn:
    """Low-latency Windows MIDI Input listener invoking callback(status, data1, data2)."""

    def __init__(self, on_message: Callable[[int, int, int], None]) -> None:
        self._on_message = on_message
        self._lock = threading.Lock()
        self._handle: Optional[wintypes.HANDLE] = None
        self._cb_ref = None  # Keep ctypes callback alive while WinMM holds pointer!
        self._leaked_cbs: list = []  # Retain unclosed callback refs so GC never frees a live WinMM trampoline
        self._closing: bool = False
        self.device_name: str = ""
        self.is_open: bool = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def open(self, device_id: int, device_name: str = "") -> Tuple[bool, str]:
        self.close()
        winmm = _get_winmm()
        if winmm is None or _MIDI_IN_PROC is None:
            return False, "WinMM MIDI is only available on Windows."

        with self._lock:
            self._closing = False

            def _proc(_hmidi, msg, _inst, param1, _param2):
                if self._closing:
                    return
                if msg == MIM_CLOSE:
                    self.is_open = False
                    self.device_name = ""
                    return
                if msg == MIM_DATA:
                    val = int(param1)
                    status = val & 0xFF
                    data1 = (val >> 8) & 0x7F
                    data2 = (val >> 16) & 0x7F
                    try:
                        self._on_message(status, data1, data2)
                    except Exception:
                        pass

            self._cb_ref = _MIDI_IN_PROC(_proc)
            handle = wintypes.HANDLE()
            cb_addr = ctypes.cast(self._cb_ref, ctypes.c_void_p).value or 0
            res = winmm.midiInOpen(
                ctypes.byref(handle),
                wintypes.UINT(device_id),
                cb_addr,
                0,
                CALLBACK_FUNCTION,
            )
            if res != 0:
                self._cb_ref = None
                return False, f"midiInOpen failed (WinMM error {res}; device may be in use by Rekordbox/Serato/Traktor)"

            res_start = winmm.midiInStart(handle)
            if res_start != 0:
                winmm.midiInClose(handle)
                self._cb_ref = None
                return False, f"midiInStart failed (WinMM error {res_start})"

            self._handle = handle
            self.device_name = device_name
            self.is_open = True
            return True, f"Connected MIDI Input: {device_name}"

    def close(self) -> None:
        with self._lock:
            self._closing = True
            closed_ok = True
            if self._handle is not None:
                winmm = _get_winmm()
                if winmm is not None:
                    try:
                        winmm.midiInStop(self._handle)
                        winmm.midiInReset(self._handle)
                        res = winmm.midiInClose(self._handle)
                        closed_ok = (res == 0)
                    except Exception:
                        closed_ok = False
                self._handle = None
            if closed_ok:
                self._cb_ref = None
            elif self._cb_ref is not None:
                self._leaked_cbs.append(self._cb_ref)
                self._cb_ref = None
            self.is_open = False
            self.device_name = ""


class WinMMMidiOut:
    """Windows MIDI Output sender for lighting up hardware controller LEDs (Play, Cue, Sync, Hot Cues)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._handle: Optional[wintypes.HANDLE] = None
        self.device_name: str = ""
        self.is_open: bool = False

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def open(self, device_id: int, device_name: str = "") -> Tuple[bool, str]:
        self.close()
        winmm = _get_winmm()
        if winmm is None:
            return False, "WinMM MIDI is only available on Windows."
        with self._lock:
            handle = wintypes.HANDLE()
            res = winmm.midiOutOpen(ctypes.byref(handle), wintypes.UINT(device_id), 0, 0, 0)
            if res != 0:
                return False, f"midiOutOpen failed (WinMM error {res})"
            self._handle = handle
            self.device_name = device_name
            self.is_open = True
            return True, f"Connected MIDI Output (LEDs): {device_name}"

    def send_short(self, status: int, data1: int, data2: int) -> None:
        winmm = _get_winmm()
        if winmm is None:
            return
        should_close = False
        with self._lock:
            if self._handle is None:
                return
            packed = (status & 0xFF) | ((data1 & 0x7F) << 8) | ((data2 & 0x7F) << 16)
            try:
                res = int(winmm.midiOutShortMsg(self._handle, wintypes.DWORD(packed)))
                if res in (MMSYSERR_INVALHANDLE, MMSYSERR_NODRIVER):
                    should_close = True
            except Exception:
                pass
        if should_close:
            self.close()

    def send_note(self, channel_1based: int, note: int, velocity: int) -> None:
        ch = max(0, min(15, channel_1based - 1))
        self.send_short(0x90 | ch, note, velocity)

    def send_cc(self, channel_1based: int, cc: int, value: int) -> None:
        ch = max(0, min(15, channel_1based - 1))
        self.send_short(0xB0 | ch, cc, value)

    def close(self) -> None:
        with self._lock:
            if self._handle is not None:
                winmm = _get_winmm()
                if winmm is not None:
                    try:
                        winmm.midiOutReset(self._handle)
                        winmm.midiOutClose(self._handle)
                    except Exception:
                        pass
                self._handle = None
            self.is_open = False
            self.device_name = ""
