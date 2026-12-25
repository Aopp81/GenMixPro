# GenMix Pro v1.0.0

A native Windows desktop DJ mixing studio built for live manual mixing, harmonic & Musical Landscape **AI Auto-Mix**, **USB-MIDI DJ controllers**, localized online music stores, and built-in **YuE2-3B-ONNX** neural track generation (with optional reuse of existing local YuE2 weights or 1-click download).

![GenMix Pro v1.0.0 Studio Interface](docs/screenshot-main.png)

---

## Key Features

### 1. Pro 2-Deck DJ Audio Engine & DSP
- **Dual Decks (A / B)** with 4-point Catmull-Rom Cubic Hermite resampling, ±16% / ±50% tempo pitch fader, responsive pitch bend (`-` / `+`) & paused nudge, **⏮ Back-to-Start**, **Hold-to-Audition CUE**, **±4-beat Beatjump**, click-free raised-cosine **Beat Looping** (`1/4`–`32` beats), **8 persistent Hot Cues per track**, de-clicked seek/rewind crossfades, and **Auto-Master (MST)** handoff when an active deck stops or fades out.
- **Precision Drum Sync & Elastic Beatgrid Lock**: Zero-phase kick-attack onset detection (`4 ms`), sub-`0.01 BPM` refinement, 4-beat **Bar-1 downbeat lock**, automatic elastic tempo tracking for drifting/YuE2 AI tracks, atomic zero-slip synced transition launches (`start_synced_deck`), and a tight proportional real-time phase-lock loop.
- **Flat-Summing 3-Band Isolator Kill EQ**: 24 dB/oct 4th-order Linkwitz-Riley (LR4) crossovers (`260 Hz` / `2400 Hz`) with `< 0.1 dB` passband ripple, full kill switches, and a `FLAT` reset button.
- **Bipolar Resonant Combo Filter**: Smooth LP/HP sweep per deck.
- **5 Real-Time Club FX Units** with natural tail draining:
  - `Echo Delay` (bandpassed stereo ping-pong, beat-synced)
  - `Hall Reverb` (stereo-spread damped combs + series Schroeder all-pass diffusers)
  - `Beat Gater` (beatgrid-synced chopper)
  - `Jet Flanger` (causal sub-blocked quadrature stereo)
  - `Bitcrusher` (continuous-phase sample-rate & bit-depth reduction)
- **Master Output & Recording**: True `cos`/`sin` equal-power crossfader, transparent `-0.3 dBFS` brickwall limiter with pre-limiter `CLIP` indicator, automatic **4-channel Master (1–2) + Headphone PFL Cue (3–4)** routing on 4+ channel DJ interfaces, and **24-bit WAV Master Mix Recorder (`● REC WAV`)**.

### 2. Universal Audio Format Support & Deep Track Analysis
- **Formats**: Native decoding for **WAV, MP3, FLAC, OGG, AIFF** via `soundfile` + automatic `ffmpeg` fallback for **M4A, AAC, ALAC, MP4, OPUS, WMA**.
- **Track Analysis** (atomic `v4` disk cache + instant ~20 ms RGB preview waveforms on deck load): Zero-phase kick-attack BPM & elastic/constant beatgrid, Bar-1 downbeat detection, **Camelot Key (`1A`–`12B`)**, integrated **LUFS auto-gain**, energy scoring (`0–10`), **3-Band Musical Landscape** segmentation (`Intro`, `Groove`, `Breakdown`, `Buildup`, `Drop`, `Outro`) with color-coded overview ribbon, automatic phrase-aligned Mix-In / First-Drop / Mix-Out cue markers, and **RGB Frequency-Spectrum Waveforms**.

### 3. AI Auto-Mix & Multi-Provider AI DJ Copilot
- **Offline Harmonic & Landscape-Aware Auto-DJ (`AutoMixEngine`)**:
  - Builds harmonically matched sets (`Minimal Flow`, `Ascending`, `Peak Arc`) using Camelot & BPM compatibility.
  - **Smart Adaptive (Landscape) mode** (`TransitionPlanner`): Inspects both tracks' bar-level Low (`25–165 Hz`), Mid/Vocal (`260–2500 Hz`), and High (`>2.5 kHz`) energy curves, breakdowns, buildups, and first-drop timestamps to automatically pick and adapt the best DJ template (`Bass Swap`, `Long Blend`, `Filter Sweep` with mid-band vocal carving, `Echo Out`, or `Drop Cut`) and lock swap points to Track B's first drop.
  - Drives smooth, bar-aligned transitions directly on the visible **Channel Faders** (with manual takeover whenever you grab a fader/crossfader or stop a track mid-mix, **insert-next-in-line** on library deck load, and **user-cued `Mix Now`** from wherever you position an idle deck).
  - Pre-loads upcoming tracks asynchronously ~12 seconds before mix-out and scales transition lengths safely on short tracks.
- **Multi-Provider AI Copilot (`DJCopilot`)**:
  - **Offline Built-In** (instant natural-language DJ command parser)
  - **Local Ollama** (`http://localhost:11434`, auto-detects installed models)
  - **OpenAI-Compatible** (LM Studio, `llama.cpp`, OpenAI, OpenRouter, Groq)
  - **Google Gemini** (`google-genai` Interactions API)

> [!NOTE]
> **Auto-Mix Status (Experimental / In Testing):** Automatic mixer control (`AutoMixEngine`, `TransitionPlanner`, and landscape phrase cues) is still **basic and actively in testing**. It handles straightforward 4/4 club blends well as a starting foundation, but complex track structures, unusual tempos/breakbeats, live/drifting AI tracks, and nuanced phrasing can still sound rough or benefit from manual intervention (grabbing any fader or stopping a deck disengages Auto-Mix immediately). Contributions to sharpen phrase detection, transition curves, EQ/FX automation, and genre-aware mixing are very welcome!

### 4. Built-In Neural Music Generator (`YuE2-3B-ONNX`) & Fast Offline Synth
- **YuE2-3B-ONNX Neural Engine** (same `m-a-p/YuE2-3B` + `YuE2-Vae` models used by **Minimal Composer**):
  - **Zero duplicate download**: Automatically detects Minimal Composer's existing `modelDir` from `%APPDATA%\Minimal Instruments\Minimal Composer\settings.json`.
  - **Standalone 1-Click Download**: On PCs without Minimal Composer, click **`Download (~2.1 GB)`** directly inside `Generate WAVs…` to fetch all 14 ONNX files from `mrfakename/YuE2-3B-ONNX` with HTTP `Range` resume and atomic `.part` writes.
  - **Accurate Hybrid Execution**: Runs `ar.onnx`, `ar_dec.onnx`, and `nar.onnx` on exact `CPUExecutionProvider` (avoiding DirectML's `GroupQueryAttention` RoPE bug) and decodes 48 kHz stereo audio via DirectML GPU `vae_dec.onnx`.
  - Supports 11 genres + Custom Style, **Instrumental vs. Lyrics**, **Score Mode** (`Full Chord + Melody Plan`, `Melody Plan`, `Direct Audio`), **ODE Steps** (`8`–`32`), custom duration (`0:15`–`4:00`), live `%` progress, and non-disruptive background generation while DJing.
  - *License Note*: YuE2-3B / YuE2-Vae weights are licensed **CC BY-NC 4.0** (non-commercial use only).
- **Fast Offline Synth**: Instant ~1-second procedural beatgrid-locked WAV generator across 8 electronic genres for quick mixing and Auto-Mix testing.

### 5. Region-Localized Online Stores & 30s Preview Auditioning
- Auto-detects your Windows region (`GetUserGeoID`, e.g., `UK (GB)`, `US`, `DE`, `FR`, `AU`, `CA`, `JP`) with a persistent **Region selector**.
- Live localized **Apple iTunes Search API** (local currency + official 30s M4A previews downloadable directly onto Deck A or B).
- 1-click localized store launchers: **Beatport**, **Spotify**, **Amazon MP3**, **Apple iTunes**, **Bandcamp**, **Qobuz**, and **Juno (`juno.co.uk`)**, plus 1-click Purchase/Downloads folder auto-watching.

### 6. Hardware USB-MIDI DJ Controller Support
- Zero-dependency native Windows `winmm.dll` MIDI In/Out driver supporting **14-bit Pioneer MSB+LSB faders**, **Relative Jog Wheels**, and **MIDI LED feedback**.
- Built-in presets for **Pioneer DDJ-FLX10 / 1000 / FLX4 / 400**, **Numark Mixtrack**, **Denon DJ**, and **NI Traktor MIDI Mode**, plus **1-click Interactive MIDI Learn** and JSON mapping import/export.

> [!NOTE]
> **Hardware Disclaimer:** External USB-MIDI DJ controller support, built-in controller presets, LED feedback, and 4-channel hardware cue routing are currently **untested on physical external controllers** (verified in software/automated MIDI message tests only). You may need to adjust mappings with **MIDI Learn**—feedback, bug reports, and tested controller preset PRs are very welcome!

### 7. Library & Default Media Path Management
- **`Default Path…`** sets your preferred default media folder (saved in `QSettings`) for startup library loading, file browsers, generated WAVs, and `<Default Path>\Recordings`.
- Recursive **Auto-Watch** (`QFileSystemWatcher` + 2-poll write-stability checks + manual **`↻ Refresh`**) so newly added or exported audio files import safely once fully written.
- Drag-and-drop tracks onto Deck A, Deck B, or the AI Queue; right-click **`Open Containing Folder`** uses Windows's native `SHOpenFolderAndSelectItems` Shell API to reveal and highlight the exact audio file (even with spaces, commas, or brackets in paths).

---

## Quick Start

### Option A — Windows Installer (Recommended)
Download and extract the latest prebuilt Windows installer archive from the [GitHub Releases](https://github.com/Aopp81/GenMixPro/releases) page:
```text
GenMixPro-1.0.0-Setup.zip  (contains GenMixPro-1.0.0-Setup.exe)
```
No Python installation is required. `onnxruntime-directml`, `PyQt6`, `librosa`, `soxr`, `soundfile`, `sounddevice`, and all audio/MIDI dependencies are bundled.

> [!IMPORTANT]
> **Windows Security / Unblock Disclaimer (Unsigned Open-Source Build):** Because this free open-source build is not signed with a paid Windows Authenticode certificate, Windows marks downloaded archives/installers with Mark-of-the-Web and may show a **Windows Defender SmartScreen** warning.
> 1. Extract `GenMixPro-1.0.0-Setup.zip`.
> 2. Right-click `GenMixPro-1.0.0-Setup.exe` → **Properties** → check **Unblock** (bottom-right) → **Apply** → **OK** *(or in PowerShell: `Unblock-File .\GenMixPro-1.0.0-Setup.exe`)*.
> 3. If SmartScreen still prompts *"Windows protected your PC"*, click **More info** → **Run anyway**.
> 4. You can optionally verify the file SHA-256 against the checksums published on the [Releases](https://github.com/Aopp81/GenMixPro/releases) page, or build the installer yourself from source via `packaging\build_installer.ps1`.

### Option B — Run from Source (Windows / Python 3.11–3.14)
```powershell
git clone https://github.com/Aopp81/GenMixPro.git
cd GenMixPro
pip install -r requirements.txt
python run.py
```
Or double-click `launch_genmix.bat`.

---

## Keyboard Shortcuts & Mouse Tips

| Shortcut | Action |
| :--- | :--- |
| `Ctrl+1` / `Ctrl+2` | Play / Pause Deck A / Deck B |
| `Ctrl+Shift+1` / `Ctrl+Shift+2` | CUE Deck A / Deck B |
| `Ctrl+S` | Beat-Sync slave deck to Master |
| `Ctrl+M` | Trigger AI Auto-Mix transition now |
| `Ctrl+L` / `Ctrl+Shift+L` | Toggle Beat Loop on Deck A / Deck B |
| `Ctrl+F` | Focus Library Search |

- **Knobs**: Drag vertically · `Shift+Drag` for fine adjustment · Double-click or right-click to reset.
- **Waveforms**: Drag to scrub · Mouse wheel to zoom beatgrid · Click overview strip to seek.
- **Library & Queue**: Drag rows onto Deck A, Deck B, or AI Queue · Click headers to sort · Double-click an AI Queue item to change its transition style/bars.

---

## Project Structure

```text
GenMixPro/
├── LICENSE                         # GNU General Public License v3.0
├── README.md                       # Feature overview, quick start & build guide
├── run.py                          # App entry point (source & frozen .exe + Windows truststore)
├── launch_genmix.bat               # Windows launcher script
├── requirements.txt                # Python dependencies
├── docs/
│   └── screenshot-main.png         # Studio UI screenshot
├── assets/
│   ├── genmix_pro.ico              # Multi-size Windows icon
│   └── genmix_pro.png
├── packaging/
│   ├── genmix_pro.spec             # PyInstaller bundle specification
│   ├── installer.iss               # Inno Setup 6 Windows installer script
│   └── build_installer.ps1         # One-click build, smoke-test & installer compiler
├── src/
│   ├── models.py                   # Core data models (TrackInfo, TrackAnalysis, AutoMixItem, CuePoint)
│   ├── paths.py                    # Source & frozen-executable path resolution
│   ├── audio/
│   │   ├── audio_io.py             # Universal WAV/MP3/M4A/FLAC/OGG/AIFF decoder + ffmpeg fallback
│   │   ├── deck.py                 # Real-time Deck engine (resampling, loops, cues, beatjump, PFL)
│   │   ├── dsp_filters.py          # Flat-summing LR4 3-band Kill EQ & resonant combo filter
│   │   ├── fx_units.py             # 5 real-time stereo FX units with tail draining
│   │   ├── mixer_engine.py         # PortAudio/sounddevice engine, limiter, auto-master, 24-bit recorder
│   │   ├── demo_generator.py       # Fast offline multi-genre procedural WAV synth
│   │   └── yue2_generator.py       # YuE2-3B-ONNX neural music engine & resumable HF downloader
│   ├── analysis/
│   │   └── analyzer.py             # BPM, beatgrid, Camelot key, LUFS, Musical Landscape & RGB waveforms
│   ├── ai/
│   │   ├── automix_engine.py       # Bar-aligned channel-fader AI Auto-Mix engine
│   │   ├── transition_planner.py   # Landscape-aware Smart Adaptive DJ transition planner
│   │   ├── camelot.py              # Harmonic Camelot/BPM scoring & set ordering
│   │   └── copilot.py              # Offline / Ollama / OpenAI-compatible / Gemini AI DJ Copilot
│   ├── midi/
│   │   ├── winmm_midi.py           # Native Windows winmm.dll USB-MIDI In/Out driver
│   │   ├── presets.py              # Pioneer, Numark, Denon & Traktor controller presets
│   │   └── midi_controller.py      # 14-bit faders, relative jogs, LED sync & MIDI Learn
│   ├── stores/
│   │   └── store_client.py         # Region detection, localized store URLs & iTunes preview API
│   └── ui/
│       ├── main_window.py          # Main window, async workers, folder watcher & QSettings
│       ├── deck_panel.py           # Deck A/B UI & controls
│       ├── mixer_panel.py          # Center 2-channel mixer, EQ, FX, faders & crossfader
│       ├── library_panel.py        # Audio crate, Default Path, YuE2/Synth Generate WAVs dialog
│       ├── store_panel.py          # Localized Online Stores & 30s Preview hub
│       ├── ai_panel.py             # AI Auto-Mix queue & Multi-Provider Copilot settings
│       ├── midi_dialog.py          # MIDI controller manager & interactive MIDI Learn dialog
│       ├── theme.py                # Dark Traktor-inspired Qt stylesheet
│       └── widgets/                # Custom RotaryKnob, RGB WaveformWidget & VUMeter
└── tests/
    └── test_engine.py              # Expanded DSP, Auto-Mix, MIDI, Store, UI & YuE2 test suite
```

---

## Testing & Building the Installer

### Run the Full Test Suite
```powershell
python tests\test_engine.py
```
Covers LR4 EQ flatness, FX tail draining, brickwall limiter/crossfader/loops, zero-phase kick-attack & elastic drum-sync alignment, BPM/Camelot/Landscape analysis, Auto-Mix transitions, MP3/M4A decoding, regional store URLs, Pioneer DDJ-FLX10 14-bit MIDI & 4-ch PFL, PyQt6 UI & ephemeral smoke tests, Explorer path reveal, Default Media Path persistence, resumable YuE2 model downloader, and live isolated YuE2-3B-ONNX generation with RoPE logit-sharpness regression check.

### Rebuild the Windows Installer
Requires **PyInstaller** and **Inno Setup 6**:
```powershell
powershell -ExecutionPolicy Bypass -File packaging\build_installer.ps1
```
Outputs:
- Standalone executable bundle: `dist\GenMixPro\GenMixPro.exe`
- Windows Setup installer: `release\GenMixPro-1.0.0-Setup.exe`

---

## Contributing & Hacking

Forks, PRs, and experiments are welcome! A few easy entry points:
- **New Transition Templates:** Add or tune mix curves in `src/ai/transition_planner.py` and `src/ai/automix_engine.py`.
- **New FX Units or DSP:** Extend `src/audio/fx_units.py` or `src/audio/dsp_filters.py`.
- **New USB-MIDI Controller Presets:** Add a device preset table in `src/midi/presets.py`.
- **AI Copilot Providers:** Configure any OpenAI-compatible local/cloud endpoint via **AI Setup**, or extend `src/ai/copilot.py`.

---

## License & Credits

- **GenMix Pro Source Code:** Licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE). Free to use, study, modify, and share.
- **YuE2-3B-ONNX Model Weights (Optional Download):** Downloaded on demand from Hugging Face (`mrfakename/YuE2-3B-ONNX`, not bundled in this repository) and licensed separately under **CC BY-NC 4.0** (non-commercial use only; credits `m-a-p/YuE2-3B` and `mrfakename`).
