"""Runtime path helpers supporting both source execution and frozen Windows installer (.exe) builds."""

from __future__ import annotations

import ctypes
import os
import sys

APP_NAME = "GenMix Pro"
APP_VERSION = "1.0.0"
_LEGACY_APP_NAME = "MinimalMix Pro"
_LEGACY_MIGRATED = False


def get_user_documents_root() -> str:
    """Resolve user's real Windows Documents folder (honoring OneDrive/Known Folder redirection)."""
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            class _GUID(ctypes.Structure):
                _fields_ = [
                    ("Data1", wintypes.DWORD),
                    ("Data2", wintypes.WORD),
                    ("Data3", wintypes.WORD),
                    ("Data4", ctypes.c_ubyte * 8),
                ]

            # FOLDERID_Documents = {FDD39AD0-238F-46AF-ADB4-6C85480369C7}
            fid = _GUID(
                0xFDD39AD0,
                0x238F,
                0x46AF,
                (ctypes.c_ubyte * 8)(0xAD, 0xB4, 0x6C, 0x85, 0x48, 0x03, 0x69, 0xC7),
            )
            shell32 = ctypes.WinDLL("shell32")
            ole32 = ctypes.WinDLL("ole32")
            shell32.SHGetKnownFolderPath.argtypes = [
                ctypes.POINTER(_GUID),
                wintypes.DWORD,
                wintypes.HANDLE,
                ctypes.POINTER(ctypes.c_wchar_p),
            ]
            shell32.SHGetKnownFolderPath.restype = ctypes.c_long
            ole32.CoTaskMemFree.argtypes = [ctypes.c_void_p]
            ole32.CoTaskMemFree.restype = None

            p_path = ctypes.c_wchar_p()
            hr = shell32.SHGetKnownFolderPath(ctypes.byref(fid), 0, None, ctypes.byref(p_path))
            try:
                if hr == 0 and p_path.value:
                    resolved = str(p_path.value)
                    if os.path.isdir(resolved):
                        return resolved
            finally:
                if p_path.value is not None:
                    ole32.CoTaskMemFree(p_path)
        except Exception:
            pass
    return os.path.join(os.path.expanduser("~"), "Documents")


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def get_bundle_dir() -> str:
    """Read-only bundle root containing assets (ico, etc.)."""
    if is_frozen():
        return str(getattr(sys, "_MEIPASS", os.path.dirname(sys.executable)))
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def get_user_data_dir() -> str:
    """Writable directory for caches, hot cues, preview clips, and MIDI mappings."""
    global _LEGACY_MIGRATED
    if is_frozen():
        base = os.environ.get("LOCALAPPDATA") or os.path.expanduser("~")
        path = os.path.join(base, APP_NAME)
        os.makedirs(path, exist_ok=True)
        # One-time atomic migration of analysis cache & MIDI mappings from legacy MinimalMix Pro folder
        sentinel = os.path.join(path, ".migrated_from_minimalmix")
        if not _LEGACY_MIGRATED and not os.path.exists(sentinel):
            legacy = os.path.join(base, _LEGACY_APP_NAME)
            if os.path.isdir(legacy):
                import shutil

                for sub in (".analysis_cache", "midi_mappings"):
                    src_sub = os.path.join(legacy, sub)
                    dst_sub = os.path.join(path, sub)
                    tmp_sub = os.path.join(path, f"{sub}.tmp_migrate")
                    if os.path.isdir(src_sub) and not os.path.exists(dst_sub):
                        try:
                            if os.path.exists(tmp_sub):
                                shutil.rmtree(tmp_sub, ignore_errors=True)
                            shutil.copytree(src_sub, tmp_sub)
                            os.replace(tmp_sub, dst_sub)
                        except OSError:
                            shutil.rmtree(tmp_sub, ignore_errors=True)
            try:
                with open(sentinel, "w", encoding="utf-8") as sf:
                    sf.write("1")
            except OSError:
                pass
            _LEGACY_MIGRATED = True
        return path
    return get_bundle_dir()


def get_documents_dir() -> str:
    """User-visible directory for Recorded Mixes and Generated WAVs."""
    if is_frozen():
        docs = os.path.join(get_user_documents_root(), APP_NAME)
        os.makedirs(docs, exist_ok=True)
        return docs
    return get_bundle_dir()
