# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller build specification for GenMix Pro v1.0.0 (Windows x64)."""

import os
from PyInstaller.utils.hooks import collect_all, collect_data_files, collect_submodules

PROJECT_ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))

datas = [
    (os.path.join(PROJECT_ROOT, "assets", "genmix_pro.ico"), "assets"),
]
binaries = []
hiddenimports = [
    "scipy.signal",
    "scipy.special._ufuncs",
    "scipy.fft",
    "scipy.ndimage",
    "scipy.sparse",
    "scipy.linalg",
    "scipy.interpolate",
    "sklearn.utils._typedefs",
    "anyio._backends._asyncio",
    "pydantic",
    "pydantic_core",
    "soundfile",
    "sounddevice",
    "soxr",
    "pyloudnorm",
    "librosa",
    "lazy_loader",
    "requests",
    "certifi",
    "truststore",
    "google.genai",
    "onnxruntime",
]

for pkg in ("soundfile", "_soundfile_data", "sounddevice", "_sounddevice_data", "soxr", "librosa", "pyloudnorm", "lazy_loader", "onnxruntime"):
    d, b, h = collect_all(pkg)
    datas += d
    binaries += b
    hiddenimports += h

for pkg in ("certifi",):
    datas += collect_data_files(pkg)

for pkg in ("google.genai", "scipy.signal", "truststore"):
    try:
        hiddenimports += collect_submodules(pkg)
    except Exception:
        pass

# Deduplicate hiddenimports
hiddenimports = sorted(set(hiddenimports))

excludes = [
    "tkinter",
    "matplotlib",
    "IPython",
    "jupyter",
    "notebook",
    "pytest",
    "PyQt6.QtWebEngineCore",
    "PyQt6.QtWebEngineWidgets",
    "PyQt6.Qt3DCore",
    "PyQt6.Qt3DRender",
    "PyQt6.QtQml",
    "PyQt6.QtQuick",
    "PyQt6.QtSql",
    "PyQt6.QtBluetooth",
    "PyQt6.QtNfc",
    "PyQt6.QtPositioning",
    "PyQt6.QtSensors",
    "PyQt6.QtSerialPort",
    "PyQt6.QtTest",
    "PyQt6.QtXml",
]

a = Analysis(
    [os.path.join(PROJECT_ROOT, "run.py")],
    pathex=[PROJECT_ROOT],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=excludes,
    noarchive=False,
    optimize=0,
)

pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="GenMixPro",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=os.path.join(PROJECT_ROOT, "assets", "genmix_pro.ico"),
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="GenMixPro",
)
