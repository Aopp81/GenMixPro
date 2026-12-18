"""YuE2-3B ONNX Neural Music Generator for GenMix Pro.

Runs m-a-p/YuE2-3B + YuE2-Vae (mrfakename/YuE2-3B-ONNX, CC BY-NC 4.0) locally,
reusing any already-downloaded ONNX weights with DirectML GPU acceleration (VAE)
and multi-threaded CPU inference (AR + NAR).
"""

from __future__ import annotations

import base64
import datetime
import gc
import json
import math
import os
import re
import sys
import time
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import requests
import soundfile as sf

from ..paths import get_user_data_dir, get_user_documents_root

# YuE2-3B architecture constants (matching mrfakename/YuE2-3B-ONNX)
H = 2048
L = 28
NKV = 8
HD = 128
LAT = 64
HOP = 1920
YUE2_SR = 48000

EOD = 151643
ABC_START = 151847
ABC_END = 151848
MUSIC_START = 151851
MUSIC_END = 151852
CODEC_OFFSET = 151853
CODEC_SIZE = 32768

SCORE_INSTRUCTIONS: Dict[str, str] = {
    "off": "Generate music with codec tokens from the given conditions.",
    "melody": (
        "Generate a melody-only ABC transcription without chord symbols, "
        "then generate music with codec tokens from the given conditions."
    ),
    "full": (
        "Generate a chord-annotated ABC transcription, "
        "then generate music with codec tokens from the given conditions."
    ),
}

ABC_CFG = dict(
    temperature=0.7,
    top_p=0.9,
    top_k=30,
    repetition_penalty=1.005,
    penalty_window=100,
    min_tokens=32,
)

SEM_CFG = dict(
    temperature=1.0,
    top_p=0.95,
    top_k=100,
    repetition_penalty=1.2,
    penalty_window=50,
    min_tokens=200,
)

REQUIRED_MODEL_FILES: Tuple[str, ...] = (
    "ar.onnx",
    "ar.onnx_data_0",
    "ar.onnx_data_1",
    "ar_dec.onnx",
    "head_abc.onnx_data_0",
    "head_sem.onnx_data_0",
    "nar.onnx",
    "nar.onnx_data_0",
    "nar.onnx_data_1",
    "vae_dec.onnx",
    "embed_q4.bin",
    "embed_q4.json",
    "qwen.tiktoken",
)

# Diverse style tag variations per DJ genre so multi-track generation yields distinct songs
YUE2_GENRE_STYLES: Dict[str, List[str]] = {
    "Minimal Techno": [
        "minimal techno, 125 bpm, hypnotic sub bass, crisp micro percussion, dark warehouse groove, analog modular synth",
        "minimal techno, 124 bpm, deep rolling bassline, dubby chord stabs, stripped-back Berlin club groove, spacious reverb",
        "minimal techno, 126 bpm, punchy four-on-the-floor kick, clicks and cuts, resonant filter sweeps, nocturnal",
        "minimal techno, 123 bpm, rubbery sub groove, subtle acid bleeps, minimal hi-hat shuffle, afterhours atmosphere",
    ],
    "Deep House": [
        "deep house, 121 bpm, warm Fender Rhodes chords, lush analog pads, soulful sub bass, crisp house groove",
        "deep house, 120 bpm, jazzy electric piano, silky bassline, mellow sunset vibes, atmospheric synth textures",
        "deep house, 122 bpm, classic Chicago organ stabs, deep pumping kick, smooth lounge percussion, midnight groove",
        "deep house, 119 bpm, warm tape-saturated pads, melodic synth plucks, hypnotic deep bass, late night club",
    ],
    "Tech House": [
        "tech house, 126 bpm, bouncy rolling bassline, punchy club kick, crisp claps, groovy percussive synth stabs, energetic",
        "tech house, 127 bpm, funky sub bass, latin tribal percussion, catchy filtered vocal chops, peak-time club roller",
        "tech house, 125 bpm, tight driving drums, gritty analog bass, rhythmic risers, dancefloor weapon",
        "tech house, 126 bpm, swinging hi-hats, infectious bass hook, warehouse rave energy, polished club mix",
    ],
    "Acid Techno": [
        "acid techno, 134 bpm, squelching TB-303 acid bassline, pounding distorted kick, industrial hi-hats, high energy rave",
        "acid techno, 136 bpm, aggressive resonant 303 lead, dark warehouse atmosphere, relentless 909 drums, hypnotic",
        "acid techno, 132 bpm, bubbling acid arpeggios, heavy sub kick, metallic percussion, underground club",
        "acid techno, 135 bpm, raw analog acid synth, driving techno groove, intense filter modulation, nocturnal rave",
    ],
    "Progressive Melodic": [
        "melodic techno, 124 bpm, emotional analog synth arpeggios, soaring atmospheric pads, deep rolling bass, euphoric",
        "progressive house, 123 bpm, lush cinematic strings, warm plucky synth melody, driving four-on-the-floor groove, uplifting",
        "melodic progressive, 125 bpm, shimmering synth lead, wide stereo pads, hypnotic bassline, festival sunrise vibe",
        "progressive house, 122 bpm, dreamy piano motif, evolving filter sweeps, deep warm sub, emotional electronic journey",
    ],
    "Melodic Drum & Bass": [
        "liquid drum and bass, 174 bpm, rolling crisp breakbeats, warm Reese bass, lush atmospheric pads, soulful piano",
        "melodic drum and bass, 172 bpm, fast energetic breaks, euphoric synth lead, deep sub bass, futuristic club",
        "liquid dnb, 173 bpm, silky rhodes chords, tight snappy snare, rolling sub groove, late night drive vibe",
        "drum and bass, 174 bpm, punchy two-step breakbeat, cinematic synth swell, heavy sub bassline, uplifting",
    ],
    "Dub Techno": [
        "dub techno, 118 bpm, tape-delayed minor chord stabs, deep sub bass, vinyl crackle, hypnotic Berlin dub atmosphere",
        "dub techno, 120 bpm, cavernous spring reverb chords, warm analog pulse, subtle shuffled hats, meditative late night",
        "dub techno, 117 bpm, foggy atmospheric pads, echoing synth chords, steady deep kick, underwater dub vibe",
        "dub techno, 119 bpm, analog tape echo, moody minimal chords, heavy warm sub, hypnotic underground groove",
    ],
    "Ambient / Downtempo": [
        "downtempo electronic, 98 bpm, lush evolving ambient pads, warm analog arpeggios, soft trip-hop groove, dreamy",
        "ambient chillout, 96 bpm, shimmering synth textures, gentle electric piano, deep soft bass, peaceful nocturnal",
        "organic downtempo, 100 bpm, acoustic guitar harmonics, soft breakbeat percussion, warm atmospheric synths, mellow",
        "chillwave downtempo, 102 bpm, nostalgic analog synth chords, silky bass, relaxed groove, sunset sky",
    ],
    "City Pop": [
        "city pop, 110 bpm, english female vocals, slap bass, electric piano, brass stabs, groovy, night drive",
        "city pop, 114 bpm, funky rhythm guitar, shimmering DX7 synth, bright brass section, upbeat 80s Tokyo vibe",
        "synth funk city pop, 108 bpm, smooth bass groove, warm Rhodes chords, glossy retro drums, neon highway",
        "disco city pop, 116 bpm, sparkling strings, tight funky bass, retro synthesizers, joyful midnight dance",
    ],
    "Synthwave": [
        "synthwave, 118 bpm, retro 80s analog arpeggios, gated reverb snare, punchy Juno bass, neon outrun night drive",
        "retrowave, 112 bpm, nostalgic lead synth, warm lush pads, cruising drum machine groove, cybernetic atmosphere",
        "darksynth, 124 bpm, aggressive analog bass, cinematic retro brass, pounding 80s drums, midnight chase",
        "dreamwave synthwave, 106 bpm, shimmering chorus guitars, dreamy vintage synths, emotional retro melody",
    ],
    "Lo-Fi Hip Hop": [
        "lo-fi hip hop, 84 bpm, dusty boom bap drums, warm jazzy Rhodes chords, soft vinyl crackle, mellow bass, chill study",
        "jazz hop lo-fi, 88 bpm, mellow electric guitar, laid-back swing beat, warm upright bass, cozy rainy night",
        "chillhop, 82 bpm, dreamy muted piano, crisp lo-fi snare, gentle synth pad, nostalgic late night beats",
        "boom bap instrumental, 90 bpm, soulful sampled chords, deep warm bass, classic hip hop groove, relaxed",
    ],
}

DEFAULT_INSTRUMENTAL_LYRICS = "[Intro]\n\n[Verse]\n\n[Chorus]\n\n[Outro]\n"


class YuE2CancelledError(RuntimeError):
    """Raised when the user cancels a running YuE2 generation."""


@dataclass
class YuE2GenerationResult:
    wav_path: str
    title: str
    style: str
    seed: int
    duration_sec: float
    abc_score: str
    timing: Dict[str, float]
    backend: str


YUE2_HF_BASE_URL = "https://huggingface.co/mrfakename/YuE2-3B-ONNX/resolve/main/"

# Expected sizes (bytes) for accurate overall download progress display
YUE2_DOWNLOAD_FILES: Tuple[Tuple[str, int], ...] = (
    ("embed_q4.json", 45),
    ("LICENSE", 20309),
    ("ar.onnx", 182392),
    ("ar_dec.onnx", 184273),
    ("nar.onnx", 227395),
    ("qwen.tiktoken", 2561218),
    ("head_sem.onnx_data_0", 38798496),
    ("vae_dec.onnx", 132815063),
    ("head_abc.onnx_data_0", 179546496),
    ("embed_q4.bin", 236314880),
    ("ar.onnx_data_1", 402636800),
    ("nar.onnx_data_1", 415027200),
    ("nar.onnx_data_0", 416219136),
    ("ar.onnx_data_0", 418631680),
)


def get_default_yue2_download_dir() -> str:
    """Default local folder for GenMix Pro's standalone YuE2-3B-ONNX weights."""
    return os.path.join(get_user_data_dir(), "models", "YuE2-3B-ONNX")


def validate_yue2_model_dir(model_dir: str) -> Tuple[bool, List[str]]:
    """Return (is_valid, missing_filenames) for a YuE2-3B-ONNX folder."""
    if not model_dir or not os.path.isdir(model_dir):
        return False, list(REQUIRED_MODEL_FILES)
    p = Path(model_dir)
    missing = [fname for fname in REQUIRED_MODEL_FILES if not ((p / fname).is_file() and (p / fname).stat().st_size > 0)]
    return len(missing) == 0, missing


def detect_yue2_model_dir(preferred: str = "") -> str:
    """Auto-detect the YuE2-3B-ONNX model directory (GenMix Pro download dir, legacy cache, or external installs)."""
    candidates: List[str] = []
    if preferred:
        candidates.append(preferred)

    env_dir = os.environ.get("YUE2_MODEL_DIR", "").strip()
    if env_dir:
        candidates.append(env_dir)

    candidates.append(get_default_yue2_download_dir())

    local_appdata = os.environ.get("LOCALAPPDATA", "")
    if local_appdata:
        candidates.append(os.path.join(local_appdata, "MinimalMix Pro", "models", "YuE2-3B-ONNX"))

    # Read Minimal Composer's settings.json on Windows (%APPDATA%\Minimal Instruments\Minimal Composer\settings.json)
    appdata = os.environ.get("APPDATA", "")
    if appdata:
        mc_settings = os.path.join(appdata, "Minimal Instruments", "Minimal Composer", "settings.json")
        if os.path.isfile(mc_settings):
            try:
                with open(mc_settings, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                mdir = str(cfg.get("modelDir", "") or "").strip()
                if mdir:
                    candidates.append(mdir)
            except Exception:
                pass

    docs = get_user_documents_root()
    home = os.path.expanduser("~")
    candidates.extend(
        [
            os.path.join(docs, "music"),
            os.path.join(docs, "Minimal Composer", "models"),
            os.path.join(docs, "Minimal Composer"),
            os.path.join(home, "Documents", "music"),
            os.path.join(home, "Documents", "Minimal Composer", "models"),
            os.path.join(home, "Documents", "Minimal Composer"),
        ]
    )

    for cand in candidates:
        ok, _ = validate_yue2_model_dir(cand)
        if ok:
            return os.path.abspath(cand)
    return ""


def download_yue2_models(
    dest_dir: str,
    base_url: str = YUE2_HF_BASE_URL,
    progress_cb: Optional[Callable[[float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    session_out: Optional[List[requests.Session]] = None,
) -> str:
    """Download all required mrfakename/YuE2-3B-ONNX model files with validated resume & atomic writes."""
    dest = Path(dest_dir)
    dest.mkdir(parents=True, exist_ok=True)
    base = base_url.rstrip("/") + "/"

    total_est = sum(sz for _, sz in YUE2_DOWNLOAD_FILES)
    completed_bytes = 0
    for fname, est_sz in YUE2_DOWNLOAD_FILES:
        fp = dest / fname
        if fp.is_file() and fp.stat().st_size > 0:
            completed_bytes += fp.stat().st_size

    session = requests.Session()
    session.headers.update({"User-Agent": "GenMixPro/1.0", "Accept-Encoding": "identity"})
    if session_out is not None:
        session_out.append(session)

    try:
        for idx, (fname, est_sz) in enumerate(YUE2_DOWNLOAD_FILES):
            if cancel_check and cancel_check():
                raise YuE2CancelledError("Model download cancelled.")

            final_path = dest / fname
            if final_path.is_file() and final_path.stat().st_size > 0:
                continue

            part_path = dest / f"{fname}.part"
            url = base + fname
            downloaded = False

            for attempt in range(3):
                if cancel_check and cancel_check():
                    raise YuE2CancelledError("Model download cancelled.")
                existing = part_path.stat().st_size if part_path.is_file() else 0
                headers = {"Range": f"bytes={existing}-"} if existing > 0 else {}
                try:
                    with session.get(url, headers=headers, stream=True, timeout=(15, 10)) as resp:
                        if resp.status_code == 416 and existing > 0:
                            cr = resp.headers.get("Content-Range", "")
                            m_tot = re.search(r"/(\d+)$", cr)
                            if m_tot and int(m_tot.group(1)) == existing:
                                os.replace(part_path, final_path)
                                completed_bytes += final_path.stat().st_size
                                downloaded = True
                                break
                            # Oversized/corrupted partial file -> discard & retry from byte 0
                            try:
                                part_path.unlink()
                            except OSError:
                                pass
                            continue
                        resp.raise_for_status()

                        resuming = False
                        remote_total: Optional[int] = None
                        if resp.status_code == 206 and existing > 0:
                            cr = resp.headers.get("Content-Range", "")
                            m_cr = re.match(r"bytes\s+(\d+)-(\d+)/(\d+|\*)", cr)
                            if m_cr and int(m_cr.group(1)) == existing:
                                resuming = True
                                if m_cr.group(3).isdigit():
                                    remote_total = int(m_cr.group(3))
                            else:
                                # Server returned unexpected byte range -> restart cleanly from 0
                                try:
                                    part_path.unlink()
                                except OSError:
                                    pass
                                continue

                        mode = "ab" if resuming else "wb"
                        written = existing if resuming else 0
                        cl = resp.headers.get("Content-Length")
                        if remote_total is not None:
                            expected_total = remote_total
                        elif cl and cl.isdigit():
                            expected_total = written + int(cl)
                        else:
                            expected_total = est_sz

                        last_emit = 0.0
                        with open(part_path, mode) as out_f:
                            for chunk in resp.iter_content(chunk_size=65536):
                                if cancel_check and cancel_check():
                                    raise YuE2CancelledError("Model download cancelled.")
                                if not chunk:
                                    continue
                                out_f.write(chunk)
                                written += len(chunk)
                                now = time.monotonic()
                                if progress_cb and (now - last_emit >= 0.12 or written >= expected_total):
                                    last_emit = now
                                    overall = min(100.0, ((completed_bytes + written) / max(1, total_est)) * 100.0)
                                    mb_done = (completed_bytes + written) / (1024 * 1024)
                                    mb_tot = total_est / (1024 * 1024)
                                    progress_cb(
                                        overall,
                                        f"[{idx + 1}/{len(YUE2_DOWNLOAD_FILES)}] {fname} — "
                                        f"{mb_done:.0f} / {mb_tot:.0f} MB ({overall:.1f}%)",
                                    )

                        if written <= 0:
                            raise IOError(f"Empty download received for {fname}")
                        if (remote_total is not None or (cl and cl.isdigit())) and written != expected_total:
                            raise IOError(f"Incomplete download for {fname}: {written}/{expected_total} bytes")

                    os.replace(part_path, final_path)
                    completed_bytes += final_path.stat().st_size
                    downloaded = True
                    break
                except YuE2CancelledError:
                    raise
                except Exception:
                    if cancel_check and cancel_check():
                        raise YuE2CancelledError("Model download cancelled.")
                    if attempt >= 2:
                        raise
                    for _ in range(int((1.5 * (attempt + 1)) / 0.1)):
                        if cancel_check and cancel_check():
                            raise YuE2CancelledError("Model download cancelled.")
                        time.sleep(0.1)

            if not downloaded:
                raise IOError(f"Failed to download {fname} after 3 attempts.")
    finally:
        session.close()

    ok, missing = validate_yue2_model_dir(str(dest))
    if not ok:
        raise RuntimeError(f"Download finished but required files are still missing: {', '.join(missing[:5])}")
    if progress_cb:
        progress_cb(100.0, "All YuE2-3B-ONNX model weights downloaded and verified!")
    return os.path.abspath(str(dest))


def is_onnxruntime_available() -> Tuple[bool, List[str]]:
    """Check if onnxruntime is importable and return available execution providers."""
    try:
        import onnxruntime as ort

        return True, list(ort.get_available_providers())
    except Exception:
        return False, []


# ---------------------------------------------------------------------------
# Pure-Python Qwen Byte-Level BPE Tokenizer (qwen.tiktoken)
# ---------------------------------------------------------------------------
def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def _qwen_pretokenize(text: str) -> List[str]:
    """Pure-Python equivalent of Qwen tiktoken PAT (no external regex dependency)."""
    n = len(text)
    i = 0
    out: List[str] = []
    while i < n:
        c = text[i]
        # 1. English contractions: '(?:s|t|re|ve|m|ll|d) (case-insensitive)
        if c == "'":
            low3 = text[i : i + 3].lower()
            if low3 in ("'re", "'ve", "'ll"):
                out.append(text[i : i + 3])
                i += 3
                continue
            low2 = text[i : i + 2].lower()
            if low2 in ("'s", "'t", "'m", "'d"):
                out.append(text[i : i + 2])
                i += 2
                continue
        # 2. [^\r\n\p{L}\p{N}]?\p{L}+
        if _is_letter(c):
            j = i + 1
            while j < n and _is_letter(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        if c not in "\r\n" and not _is_number(c) and i + 1 < n and _is_letter(text[i + 1]):
            j = i + 2
            while j < n and _is_letter(text[j]):
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 3. \p{N}
        if _is_number(c):
            out.append(c)
            i += 1
            continue
        # 4. ' '?[^\s\p{L}\p{N}]+[\r\n]*
        if (not c.isspace() and not _is_letter(c) and not _is_number(c)) or (
            c == " "
            and i + 1 < n
            and not text[i + 1].isspace()
            and not _is_letter(text[i + 1])
            and not _is_number(text[i + 1])
        ):
            j = i + (2 if c == " " else 1)
            while j < n and not text[j].isspace() and not _is_letter(text[j]) and not _is_number(text[j]):
                j += 1
            while j < n and text[j] in "\r\n":
                j += 1
            out.append(text[i:j])
            i = j
            continue
        # 5. \s*[\r\n]+ | \s+(?!\S) | \s+
        if c.isspace():
            j = i
            while j < n and text[j].isspace() and text[j] not in "\r\n":
                j += 1
            if j < n and text[j] in "\r\n":
                while j < n and text[j] in "\r\n":
                    j += 1
                out.append(text[i:j])
                i = j
                continue
            if j < n and j - i > 1:
                out.append(text[i : j - 1])
                i = j - 1
                continue
            out.append(text[i:j])
            i = j
            continue
        out.append(c)
        i += 1
    return out


class QwenTokenizer:
    """Byte-level BPE tokenizer reading qwen.tiktoken."""

    def __init__(self, tiktoken_path: Path) -> None:
        self.ranks: Dict[bytes, int] = {}
        self.decoder: Dict[int, bytes] = {}
        with open(tiktoken_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                sp = line.find(" ")
                if sp <= 0:
                    continue
                raw = base64.b64decode(line[:sp])
                rank = int(line[sp + 1 :])
                self.ranks[raw] = rank
                self.decoder[rank] = raw
        self._cache: Dict[bytes, List[int]] = {}

    def _bpe(self, piece: bytes) -> List[int]:
        direct = self.ranks.get(piece)
        if direct is not None:
            return [direct]
        cached = self._cache.get(piece)
        if cached is not None:
            return cached
        parts = [bytes([b]) for b in piece]
        while len(parts) > 1:
            best = 1 << 30
            bi = -1
            for k in range(len(parts) - 1):
                rk = self.ranks.get(parts[k] + parts[k + 1])
                if rk is not None and rk < best:
                    best = rk
                    bi = k
            if bi < 0:
                break
            parts[bi : bi + 2] = [parts[bi] + parts[bi + 1]]
        out = [self.ranks[p] for p in parts]
        if len(self._cache) < 50000:
            self._cache[piece] = out
        return out

    def encode(self, text: str) -> List[int]:
        norm = unicodedata.normalize("NFC", text)
        ids: List[int] = []
        for chunk in _qwen_pretokenize(norm):
            ids.extend(self._bpe(chunk.encode("utf-8")))
        return ids

    def decode(self, ids: List[int]) -> str:
        buf = bytearray()
        for tid in ids:
            b = self.decoder.get(tid)
            if b is not None:
                buf.extend(b)
        return buf.decode("utf-8", errors="replace")


# ---------------------------------------------------------------------------
# Q4 Asymmetric Token Embedding Table (embed_q4.bin)
# ---------------------------------------------------------------------------
class Q4EmbeddingTable:
    """Dequantizes 4-bit asymmetric per-32-block token embeddings on demand."""

    def __init__(self, model_dir: Path) -> None:
        with open(model_dir / "embed_q4.json", "r", encoding="utf-8") as f:
            meta = json.load(f)
        V = int(meta["rows"])
        expected_bytes = V * 64 * 20
        raw = np.fromfile(model_dir / "embed_q4.bin", dtype=np.uint8)
        if raw.size < expected_bytes:
            raise ValueError(f"Truncated embed_q4.bin ({raw.size} < {expected_bytes} bytes)")
        self.vocab_size = V
        self.packed = raw[: V * 64 * 16].reshape(V, 64, 16).copy()
        off = V * 64 * 16
        self.scale = raw[off : off + V * 64 * 2].view(np.float16).reshape(V, 64).astype(np.float32)
        off += V * 64 * 2
        self.mn = raw[off : off + V * 64 * 2].view(np.float16).reshape(V, 64).astype(np.float32)

    def lookup(self, ids: List[int] | np.ndarray) -> np.ndarray:
        arr = np.clip(np.asarray(ids, dtype=np.int64), 0, self.vocab_size - 1)
        p = self.packed[arr]
        q = np.stack([p & 15, p >> 4], axis=-1).reshape(len(arr), 64, 32).astype(np.float32)
        return (q * self.scale[arr][..., None] + self.mn[arr][..., None]).reshape(len(arr), H)


# ---------------------------------------------------------------------------
# Sampling & ODE Helpers (matching mrfakename/YuE2-3B-ONNX)
# ---------------------------------------------------------------------------
def _bf16_round(x: float) -> float:
    a = np.array([x], dtype=np.float32)
    u = a.view(np.uint32)
    u[0] = (u[0] + np.uint32(0x7FFF) + ((u[0] >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return float(a[0])


def _sample_topk(
    vals: np.ndarray,
    idx: np.ndarray,
    cfg: dict,
    history: List[int],
    step: int,
    end_local: int,
    rng: np.random.Generator,
    min_tokens_override: Optional[int] = None,
) -> int:
    v = vals.astype(np.float64).copy()
    min_toks = cfg["min_tokens"] if min_tokens_override is None else min_tokens_override
    if step < min_toks:
        v[idx == end_local] = -np.inf

    pen = cfg["repetition_penalty"]
    if pen != 1.0 and history:
        recent = history[-cfg["penalty_window"] :]
        uniq, cnt = np.unique(recent, return_counts=True)
        counts = dict(zip(uniq.tolist(), cnt.tolist()))
        for j, tok in enumerate(idx.tolist()):
            c = counts.get(tok)
            if c:
                a = pen ** c
                v[j] = v[j] * a if v[j] < 0 else v[j] / a

    v = v / float(cfg["temperature"])
    order = np.argsort(-v, kind="stable")[: int(cfg["top_k"])]
    sv = v[order]
    si = idx[order]
    if not np.isfinite(sv[0]):
        if step < min_toks:
            for cand in si:
                if int(cand) != end_local:
                    return int(cand)
        return int(si[0])
    p = np.exp(sv - sv[0])
    p_sum = p.sum()
    if p_sum <= 0 or not np.isfinite(p_sum):
        return int(si[0])
    p /= p_sum
    keep = (np.cumsum(p) - p) <= float(cfg["top_p"])
    keep[0] = True
    p = np.where(keep, p, 0.0)
    p /= p.sum()
    return int(si[int(rng.choice(len(p), p=p))])


def _sanitize_slug(text: str, max_len: int = 34) -> str:
    slug = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_")
    return slug[:max_len] or "Track"


def build_style_for_genre(genre: str, custom_style: str, instrumental: bool, track_idx: int) -> str:
    """Build a rich, distinct YuE2 style prompt from genre preset + optional custom style."""
    base = custom_style.strip()
    if not base:
        variants = YUE2_GENRE_STYLES.get(genre)
        if variants:
            base = variants[track_idx % len(variants)]
        else:
            base = f"{genre.lower()}, electronic dance music, punchy drums, deep bassline"

    low = base.lower()
    if instrumental:
        # Remove vocal cues (including multi-adjective phrases like "english female vocals")
        base = re.sub(r"\b(?:(?:english|japanese|chinese|male|female)\s+)*vocals?\b,?", "", base, flags=re.IGNORECASE)
        base = re.sub(r",\s*,+", ",", base).strip(" ,")
        if "instrumental" not in low:
            base = f"{base}, instrumental, no vocals"
    return base


def _recommended_cpu_threads() -> int:
    """Choose monotonic ONNX CPU thread count that stays fast while leaving CPU headroom for live DJ audio."""
    logical = os.cpu_count() or 4
    if logical <= 4:
        return max(1, logical - 1)
    if logical <= 12:
        return max(2, logical // 2)
    return max(6, min(12, (logical // 2) - 1))


# ---------------------------------------------------------------------------
# Main YuE2-3B-ONNX Engine
# ---------------------------------------------------------------------------
class YuE2Generator:
    """Runs YuE2-3B-ONNX locally from an ONNX model folder."""

    def __init__(self, model_dir: str, use_gpu: bool = True) -> None:
        ok, missing = validate_yue2_model_dir(model_dir)
        if not ok:
            raise FileNotFoundError(
                f"Incomplete YuE2-3B model folder ({model_dir}). Missing: {', '.join(missing[:5])}"
            )
        self.model_dir = Path(model_dir)
        self.use_gpu = use_gpu
        self._tok: Optional[QwenTokenizer] = None
        self._emb: Optional[Q4EmbeddingTable] = None
        self._freqs = np.exp(-math.log(10000.0) * np.arange(128, dtype=np.float32) / 128.0)

    def _ensure_assets(self) -> None:
        if self._tok is None:
            self._tok = QwenTokenizer(self.model_dir / "qwen.tiktoken")
        if self._emb is None:
            self._emb = Q4EmbeddingTable(self.model_dir)

    def _make_session(self, filename: str, allow_dml: bool = True):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3  # suppress benign ORT warnings
        so.intra_op_num_threads = _recommended_cpu_threads()
        so.inter_op_num_threads = 1
        # Disable busy-wait thread spinning so background generation NEVER starves live PortAudio playback!
        try:
            so.add_session_config_entry("session.intra_op.allow_spinning", "0")
            so.add_session_config_entry("session.inter_op.allow_spinning", "0")
        except Exception:
            pass

        avail = ort.get_available_providers()
        if self.use_gpu and allow_dml and "DmlExecutionProvider" in avail:
            so.enable_mem_pattern = False
            so.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
            providers = ["DmlExecutionProvider", "CPUExecutionProvider"]
        else:
            providers = ["CPUExecutionProvider"]

        return ort.InferenceSession(str(self.model_dir / filename), so, providers=providers)

    def _t_freq(self, raw_logit: float) -> np.ndarray:
        r = _bf16_round(raw_logit)
        ts = _bf16_round(1.0 / (1.0 + math.exp(-r)))
        a = np.float32(ts) * self._freqs
        return np.concatenate([np.cos(a), np.sin(a)])[None].astype(np.float32)

    def generate_track(
        self,
        output_dir: str,
        style: str,
        lyrics: str = "",
        duration_sec: float = 45.0,
        score_mode: str = "off",
        ode_steps: int = 12,
        seed: Optional[int] = None,
        genre_label: str = "YuE2",
        progress_cb: Optional[Callable[[str, float, str], None]] = None,
        cancel_check: Optional[Callable[[], bool]] = None,
    ) -> YuE2GenerationResult:
        """Generate a single 48 kHz 24-bit stereo WAV track using YuE2-3B-ONNX."""
        import onnxruntime as ort

        os.makedirs(output_dir, exist_ok=True)
        self._ensure_assets()
        assert self._tok is not None and self._emb is not None

        def _check_cancel() -> None:
            if cancel_check and cancel_check():
                raise YuE2CancelledError("Generation cancelled by user.")

        def _report(phase: str, pct: float, detail: str) -> None:
            if progress_cb:
                progress_cb(phase, max(0.0, min(100.0, pct)), detail)

        t_start = time.perf_counter()
        timing: Dict[str, float] = {}

        if seed is None:
            seed = int(np.random.default_rng().integers(1, 2**31 - 1))
        else:
            seed = int(seed) & 0x7FFFFFFF
        rng_abc = np.random.default_rng(seed ^ 0x9E3779B9)
        rng_sem = np.random.default_rng(seed ^ 0x5BD1E995)
        rng_nar = np.random.default_rng(seed ^ 0x2545F491)

        cot = score_mode if score_mode in SCORE_INSTRUCTIONS else "off"
        duration_sec = float(np.clip(duration_sec, 10.0, 240.0))
        ode_steps = int(np.clip(ode_steps, 6, 32))

        clean_lyrics = lyrics.strip() or DEFAULT_INSTRUMENTAL_LYRICS
        prompt_text = f"{SCORE_INSTRUCTIONS[cot]}\n[Tags]\n{style.strip()}\n[Lyrics]\n{clean_lyrics}\n"
        prefix = [EOD, *self._tok.encode(prompt_text)]
        prefix.extend([ABC_START, ABC_END, MUSIC_START] if cot == "off" else [ABC_START])

        max_sem = max(100, int(round(duration_sec * 25.0)))
        max_abc = 0 if cot == "off" else min(2048, 768 + 12 * int(math.ceil(duration_sec)))
        M = len(prefix) + max_abc + max_sem + 12

        _check_cancel()
        _report("load", 2.0, "Loading YuE2-3B AR sessions…")
        vae_ep = "DmlExecutionProvider" if (self.use_gpu and "DmlExecutionProvider" in ort.get_available_providers()) else "CPUExecutionProvider"
        backend_label = "Exact CPU AR/NAR + DirectML VAE" if vae_ep == "DmlExecutionProvider" else "Exact CPU"

        ar_sess = None
        dec_sess = None
        nar_sess = None
        vae_sess = None
        kv = None
        try:
            kv = [
                ort.OrtValue.ortvalue_from_numpy(np.zeros((1, NKV, M, HD), dtype=np.float16))
                for _ in range(2 * L)
            ]

            # 1. Prefill prefix[:-1] (load ar.onnx alone, then free before loading ar_dec.onnx to cut peak RAM!)
            _check_cancel()
            t0 = time.perf_counter()
            _report("prefill", 5.0, f"Prefilling prompt ({len(prefix)} tokens)…")
            pos = 0
            if len(prefix) > 1:
                ar_sess = self._make_session("ar.onnx", allow_dml=False)
                pre_ids = prefix[:-1]
                x_pre = self._emb.lookup(pre_ids)[None]
                b = ar_sess.io_binding()
                b.bind_cpu_input("inputs_embeds", x_pre)
                for i in range(L):
                    b.bind_ortvalue_input(f"past_key.{i}", kv[2 * i])
                    b.bind_ortvalue_input(f"past_value.{i}", kv[2 * i + 1])
                    b.bind_ortvalue_output(f"present_key.{i}", kv[2 * i])
                    b.bind_ortvalue_output(f"present_value.{i}", kv[2 * i + 1])
                tot = len(pre_ids)
                b.bind_cpu_input("seqlens_k", np.array([tot - 1], dtype=np.int32))
                b.bind_cpu_input("total_sequence_length", np.array(tot, dtype=np.int32))
                b.bind_output("hidden")
                ar_sess.run_with_iobinding(b)
                pos = tot
                ar_sess = None
                gc.collect()

            _check_cancel()
            dec_sess = self._make_session("ar_dec.onnx", allow_dml=False)
            # Pre-allocate topk output & bind KV cache ONCE (avoids copying 300-950 MB of KV tensors per token!)
            topk_buf = np.empty((1, 1024), dtype=np.float32)
            topk_val = ort.OrtValue.ortvalue_from_numpy(topk_buf)
            bd = dec_sess.io_binding()
            for i in range(L):
                bd.bind_ortvalue_input(f"past_key.{i}", kv[2 * i])
                bd.bind_ortvalue_input(f"past_value.{i}", kv[2 * i + 1])
                bd.bind_ortvalue_output(f"present_key.{i}", kv[2 * i])
                bd.bind_ortvalue_output(f"present_value.{i}", kv[2 * i + 1])
            bd.bind_ortvalue_output("topk", topk_val)
            seqlens_buf = np.zeros((1,), dtype=np.int32)
            totlen_buf = np.zeros((), dtype=np.int32)

            def _dec_step(tid: int, cur_pos: int) -> np.ndarray:
                ex = self._emb.lookup([tid])[None]
                seqlens_buf[0] = cur_pos
                totlen_buf[...] = cur_pos + 1
                bd.bind_cpu_input("inputs_embeds", ex)
                bd.bind_cpu_input("seqlens_k", seqlens_buf)
                bd.bind_cpu_input("total_sequence_length", totlen_buf)
                dec_sess.run_with_iobinding(bd)
                return topk_buf[0].copy()

            top = _dec_step(prefix[pos], pos)
            pos += 1
            timing["prefill"] = time.perf_counter() - t0

            # 2. Optional ABC musical score planning phase
            abc_ids: List[int] = []
            abc_text = ""
            if max_abc > 0:
                t0 = time.perf_counter()
                for step in range(max_abc):
                    _check_cancel()
                    vals = top[0:256]
                    idx = top[256:512].astype(np.int32)
                    tok = _sample_topk(vals, idx, ABC_CFG, abc_ids, step, EOD, rng_abc)
                    if tok == EOD:
                        break
                    abc_ids.append(tok)
                    top = _dec_step(tok, pos)
                    pos += 1
                    if step % 16 == 15:
                        tps = (step + 1) / max(time.perf_counter() - t0, 1e-6)
                        pct = 8.0 + 14.0 * min(1.0, (step + 1) / max(1, min(max_abc, 600)))
                        _report("abc", pct, f"Composing score ({len(abc_ids)} tok, {tps:.1f} tok/s)…")
                timing["abc"] = time.perf_counter() - t0
                abc_text = self._tok.decode(abc_ids)
                _dec_step(ABC_END, pos)
                pos += 1
                top = _dec_step(MUSIC_START, pos)
                pos += 1

            # 3. Semantic 25 Hz audio codec token generation
            sem_start_pct = 22.0 if max_abc > 0 else 8.0
            sem_span_pct = 55.0 - sem_start_pct
            sem_min = min(SEM_CFG["min_tokens"], max(20, max_sem - 1))
            sem: List[int] = []
            t0 = time.perf_counter()
            for step in range(max_sem):
                _check_cancel()
                vals = top[512:768]
                idx = top[768:1024].astype(np.int32)
                tok = _sample_topk(
                    vals, idx, SEM_CFG, sem, step, CODEC_SIZE, rng_sem, min_tokens_override=sem_min
                )
                if tok == CODEC_SIZE:
                    break
                sem.append(tok)
                top = _dec_step(tok + CODEC_OFFSET, pos)
                pos += 1
                if step % 15 == 14 or step == max_sem - 1:
                    el = max(time.perf_counter() - t0, 1e-6)
                    tps = (step + 1) / el
                    frac = (step + 1) / max(1, max_sem)
                    _report(
                        "sem",
                        sem_start_pct + sem_span_pct * frac,
                        f"Generating audio tokens {step + 1}/{max_sem} ({tps:.1f} tok/s)…",
                    )

            truncated = len(sem) >= max_sem
            timing["sem"] = time.perf_counter() - t0
            if len(sem) < 8:
                raise RuntimeError("YuE2 generated too few audio tokens; try a different style or seed.")

            _dec_step(MUSIC_END, pos)
            pos += 1
            bd = None
            dec_sess = None
            gc.collect()

            # 4. NAR flow-matching midpoint ODE (CPU EP for reliable GQA MultiHeadAttention)
            _check_cancel()
            _report("nar", 56.0, f"Synthesizing stereo acoustics ({ode_steps} ODE steps)…")
            nar_sess = self._make_session("nar.onnx", allow_dml=False)
            T = len(sem)
            N = T + 2
            ar_len = pos
            pos_ids = np.arange(ar_len, ar_len + N, dtype=np.int64)[None]
            ar_len_arr = np.array([ar_len], dtype=np.int64)

            def _vel(st_arr: np.ndarray, raw: float) -> np.ndarray:
                x_lat = np.zeros((1, N, LAT), dtype=np.float32)
                x_lat[0, 1:-1] = st_arr
                bn = nar_sess.io_binding()
                bn.bind_cpu_input("x_lat", x_lat)
                bn.bind_cpu_input("t_freq", self._t_freq(raw))
                bn.bind_cpu_input("position_ids", pos_ids)
                bn.bind_cpu_input("ar_len", ar_len_arr)
                for i in range(L):
                    bn.bind_ortvalue_input(f"past_key.{i}", kv[2 * i])
                    bn.bind_ortvalue_input(f"past_value.{i}", kv[2 * i + 1])
                bn.bind_output("velocity")
                nar_sess.run_with_iobinding(bn)
                return bn.copy_outputs_to_cpu()[-1][0, 1:-1]

            state = rng_nar.standard_normal((T, LAT)).astype(np.float32)
            shift = 1.0 if ode_steps >= 32 else 2.0
            grid = [
                shift * (1.0 - k / ode_steps) / (1.0 + (shift - 1.0) * (1.0 - k / ode_steps))
                for k in range(ode_steps + 1)
            ]

            def _logit(t_val: float) -> float:
                if t_val >= 1.0:
                    return 20.0
                if t_val <= 0.0:
                    return -20.0
                return float(np.clip(math.log(t_val / (1.0 - t_val)), -20.0, 20.0))

            t0 = time.perf_counter()
            for k in range(ode_steps):
                _check_cancel()
                t_cur = grid[k]
                dt = grid[k] - grid[k + 1]
                t_mid = t_cur - 0.5 * dt
                v1 = _vel(state, _logit(t_cur))
                mid = state - v1 * (0.5 * dt)
                v2 = _vel(mid, _logit(t_mid))
                state = state - v2 * dt
                if not np.isfinite(state).all():
                    raise RuntimeError("YuE2 NAR synthesis diverged (non-finite latents).")
                el = time.perf_counter() - t0
                eta = (el / (k + 1)) * (ode_steps - k - 1)
                pct = 56.0 + 36.0 * ((k + 1) / ode_steps)
                _report("nar", pct, f"Refining audio {k + 1}/{ode_steps} (ETA ~{eta:.0f}s)…")

            timing["nar"] = time.perf_counter() - t0
            nar_sess = None
            kv = None
            gc.collect()

            # 5. Tiled VAE decode (64-ch 25 Hz latent -> 48 kHz stereo PCM) with automatic CPU fallback!
            _check_cancel()
            _report("vae", 93.0, "Decoding 48 kHz stereo waveform…")
            t0 = time.perf_counter()
            z = state.T[None].astype(np.float32)
            core, halo = 128, 16

            def _decode_vae(allow_dml: bool) -> np.ndarray:
                nonlocal vae_sess
                vae_sess = self._make_session("vae_dec.onnx", allow_dml=allow_dml)
                try:
                    chunks: List[np.ndarray] = []
                    for st in range(0, T, core):
                        _check_cancel()
                        en = min(T, st + core)
                        lf = max(0, st - halo)
                        rt = min(T, en + halo)
                        a = vae_sess.run(None, {"latent": z[..., lf:rt]})[0][0]
                        if not np.isfinite(a).all():
                            raise RuntimeError("VAE produced non-finite samples")
                        cs = (st - lf) * HOP
                        need = (en - st) * HOP
                        chunks.append(a[:, cs : min(a.shape[-1], cs + need)])
                    if not chunks:
                        raise RuntimeError("VAE produced empty audio")
                    return np.concatenate(chunks, axis=-1).T.astype(np.float32)
                finally:
                    vae_sess = None
                    gc.collect()

            try:
                audio = _decode_vae(allow_dml=True)
                if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-5:
                    raise RuntimeError("VAE produced silent audio on GPU")
            except YuE2CancelledError:
                raise
            except Exception:
                if vae_ep == "DmlExecutionProvider":
                    backend_label = "Exact CPU (VAE fallback)"
                    audio = _decode_vae(allow_dml=False)
                else:
                    raise
        finally:
            ar_sess = None
            dec_sess = None
            nar_sess = None
            vae_sess = None
            kv = None
            gc.collect()

        if audio.size == 0 or float(np.max(np.abs(audio))) < 1e-5:
            raise RuntimeError("YuE2 decoded empty or silent audio.")

        # Gentle 1.5s fade-out if song hit duration ceiling
        if truncated and len(audio) > YUE2_SR * 2:
            fade_n = int(YUE2_SR * 1.5)
            audio[-fade_n:] *= np.linspace(1.0, 0.0, fade_n, dtype=np.float32)[:, None]

        # Short 10 ms fade-in & out to prevent boundary clicks
        edge = min(480, len(audio) // 10)
        if edge > 4:
            audio[:edge] *= np.linspace(0.0, 1.0, edge, dtype=np.float32)[:, None]
            audio[-edge:] *= np.linspace(1.0, 0.0, edge, dtype=np.float32)[:, None]

        peak = float(np.max(np.abs(audio)))
        if peak > 0.98:
            audio *= 0.98 / peak
        elif 1e-4 < peak < 0.70:
            # Normalize quiet generations up to a healthy DJ headroom (-1 dBFS peak)
            audio *= min(0.89 / peak, 3.0)
        audio = np.clip(audio, -1.0, 1.0)
        timing["vae"] = time.perf_counter() - t0
        timing["total"] = time.perf_counter() - t_start

        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        slug = _sanitize_slug(genre_label if genre_label != "Custom Style" else style.split(",")[0])
        fname = f"YuE2_{slug}_{stamp}_s{seed % 100000:05d}.wav"
        wav_path = os.path.join(output_dir, fname)
        # Atomic write via temp file so cancelling mid-write never leaves a corrupt WAV in output_dir!
        tmp_wav = wav_path + ".tmp"
        try:
            sf.write(tmp_wav, audio, YUE2_SR, subtype="PCM_24", format="WAV")
            os.replace(tmp_wav, wav_path)
        except Exception:
            try:
                if os.path.exists(tmp_wav):
                    os.remove(tmp_wav)
            except OSError:
                pass
            raise

        actual_dur = len(audio) / float(YUE2_SR)
        _report("done", 100.0, f"Saved {fname} ({actual_dur:.1f}s in {timing['total']:.1f}s)")

        return YuE2GenerationResult(
            wav_path=wav_path,
            title=os.path.splitext(fname)[0],
            style=style,
            seed=seed,
            duration_sec=actual_dur,
            abc_score=abc_text,
            timing=timing,
            backend=backend_label,
        )


def generate_yue2_tracks(
    output_dir: str,
    model_dir: str,
    genre: str = "Minimal Techno",
    custom_style: str = "",
    lyrics: str = "",
    instrumental: bool = True,
    duration_sec: float = 45.0,
    count: int = 1,
    score_mode: str = "off",
    ode_steps: int = 12,
    use_gpu: bool = True,
    progress_cb: Optional[Callable[[str, float, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
) -> List[str]:
    """Generate 1..N distinct YuE2-3B-ONNX stereo WAV tracks and return their paths."""
    gen = YuE2Generator(model_dir=model_dir, use_gpu=use_gpu)
    paths: List[str] = []
    total = max(1, int(count))

    for idx in range(total):
        if cancel_check and cancel_check():
            break
        style = build_style_for_genre(genre, custom_style, instrumental, idx)

        def _track_prog(phase: str, pct: float, detail: str) -> None:
            if progress_cb:
                overall = ((idx + pct / 100.0) / total) * 100.0
                prefix = f"[{idx + 1}/{total}] " if total > 1 else ""
                progress_cb(phase, overall, f"{prefix}{detail}")

        res = gen.generate_track(
            output_dir=output_dir,
            style=style,
            lyrics=lyrics,
            duration_sec=duration_sec,
            score_mode=score_mode,
            ode_steps=ode_steps,
            genre_label=genre,
            progress_cb=_track_prog,
            cancel_check=cancel_check,
        )
        paths.append(res.wav_path)

    return paths


YUE2_IPC_PREFIX = "YUE2_IPC:"


def run_yue2_worker_cli(job_json_path: str) -> int:
    """Isolated subprocess entry point for YuE2-3B generation (zero GIL/GC impact on live DJ audio)."""
    if sys.stdout is not None and hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    def _emit(payload: dict) -> None:
        if sys.stdout is None:
            return
        # Pure ASCII JSON + leading newline prevents Windows cp1252 corruption & mid-line ORT interleaving
        sys.stdout.write("\n" + YUE2_IPC_PREFIX + json.dumps(payload, ensure_ascii=True) + "\n")
        sys.stdout.flush()

    try:
        with open(job_json_path, "r", encoding="utf-8") as f:
            params = json.load(f)
    except Exception as exc:
        _emit({"type": "error", "error": f"Failed to read YuE2 job file: {exc}"})
        return 1

    cancel_flag_path = str(params.get("cancel_flag_path", "") or "")
    parent_pid = int(params.get("parent_pid", 0) or 0)
    completed_paths: List[str] = []

    # Cache parent process handle once (avoids thousands of OpenProcess/CloseHandle syscalls & handles ERROR_ACCESS_DENIED safely)
    _k32 = None
    _parent_handle = None
    _parent_poll_disabled = False
    _parent_already_dead = False
    if parent_pid > 0 and sys.platform == "win32":
        try:
            import ctypes
            from ctypes import wintypes

            _k32 = ctypes.WinDLL("kernel32", use_last_error=True)
            _k32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
            _k32.OpenProcess.restype = wintypes.HANDLE
            _k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
            _k32.WaitForSingleObject.restype = wintypes.DWORD
            _k32.CloseHandle.argtypes = [wintypes.HANDLE]
            _k32.CloseHandle.restype = wintypes.BOOL
            h = _k32.OpenProcess(0x00100000, False, parent_pid)  # SYNCHRONIZE
            if h:
                _parent_handle = h
            else:
                err = ctypes.get_last_error()
                if err == 87:  # ERROR_INVALID_PARAMETER => parent PID does not exist
                    _parent_already_dead = True
                else:
                    # e.g. ERROR_ACCESS_DENIED (5) under restricted/elevated token: disable polling rather than falsely cancelling
                    _parent_poll_disabled = True
        except Exception:
            _parent_poll_disabled = True

    def _parent_dead() -> bool:
        if _parent_already_dead:
            return True
        if _parent_poll_disabled or _parent_handle is None or _k32 is None:
            return False
        try:
            return _k32.WaitForSingleObject(_parent_handle, 0) == 0  # WAIT_OBJECT_0 => parent exited
        except Exception:
            return False

    def _is_cancelled() -> bool:
        if cancel_flag_path and os.path.exists(cancel_flag_path):
            return True
        return _parent_dead()

    try:
        gen = YuE2Generator(
            model_dir=params["model_dir"],
            use_gpu=bool(params.get("use_gpu", True)),
        )
        total = max(1, int(params.get("count", 1)))
        genre = str(params.get("genre", "Minimal Techno"))
        custom_style = str(params.get("custom_style", ""))
        instrumental = bool(params.get("instrumental", True))
        lyrics = str(params.get("lyrics", ""))
        duration_sec = float(params.get("duration_sec", 45.0))
        score_mode = str(params.get("score_mode", "off"))
        ode_steps = int(params.get("ode_steps", 12))
        output_dir = str(params["output_dir"])

        for idx in range(total):
            if _is_cancelled():
                _emit({"type": "cancelled", "paths": completed_paths})
                return 0
            style = build_style_for_genre(genre, custom_style, instrumental, idx)

            def _track_prog(_phase: str, pct: float, detail: str, i: int = idx) -> None:
                overall = ((i + pct / 100.0) / total) * 100.0
                prefix = f"[{i + 1}/{total}] " if total > 1 else ""
                _emit({"type": "progress", "pct": overall, "detail": f"{prefix}{detail}"})

            res = gen.generate_track(
                output_dir=output_dir,
                style=style,
                lyrics=lyrics,
                duration_sec=duration_sec,
                score_mode=score_mode,
                ode_steps=ode_steps,
                genre_label=genre,
                progress_cb=_track_prog,
                cancel_check=_is_cancelled,
            )
            completed_paths.append(res.wav_path)
            _emit({"type": "track_done", "path": res.wav_path})

        if _is_cancelled():
            _emit({"type": "cancelled", "paths": completed_paths})
        else:
            _emit({"type": "done", "paths": completed_paths})
        return 0
    except YuE2CancelledError:
        _emit({"type": "cancelled", "paths": completed_paths})
        return 0
    except Exception as exc:
        _emit({"type": "error", "error": str(exc)})
        return 1
    finally:
        if _parent_handle is not None and _k32 is not None:
            try:
                _k32.CloseHandle(_parent_handle)
            except Exception:
                pass
