"""Online Music Store Hub:
- Automatic Windows / OS region detection (e.g. GB, US, DE, FR, AU, CA, JP) for localized store URLs & pricing
- Live Apple iTunes Store Search API (localized by country) + official 30s M4A preview downloader for Deck A/B
- Direct localized search URLs for Beatport, Spotify, Amazon MP3, Apple iTunes, Bandcamp, Qobuz, Juno
- Automatic detection of local purchase/download folders for 1-click MP3/WAV/AIFF/M4A import
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import hashlib
import locale
import os
import re
import sys
from typing import Dict, List, Optional, Tuple
import urllib.parse
import requests


@dataclass
class StoreTrackResult:
    store: str
    title: str
    artist: str
    album: str
    genre: str
    price: str
    duration_sec: float
    preview_url: str
    store_url: str


# Regional store configurations keyed by ISO 3166-1 alpha-2 country code
SUPPORTED_REGIONS: Dict[str, dict] = {
    "GB": {
        "label": "UK (GB)",
        "amazon_domain": "amazon.co.uk",
        "apple_cc": "gb",
        "qobuz_locale": "gb-en",
        "currency": "GBP",
    },
    "US": {
        "label": "US",
        "amazon_domain": "amazon.com",
        "apple_cc": "us",
        "qobuz_locale": "us-en",
        "currency": "USD",
    },
    "DE": {
        "label": "DE",
        "amazon_domain": "amazon.de",
        "apple_cc": "de",
        "qobuz_locale": "de-de",
        "currency": "EUR",
    },
    "FR": {
        "label": "FR",
        "amazon_domain": "amazon.fr",
        "apple_cc": "fr",
        "qobuz_locale": "fr-fr",
        "currency": "EUR",
    },
    "NL": {
        "label": "NL",
        "amazon_domain": "amazon.nl",
        "apple_cc": "nl",
        "qobuz_locale": "nl-nl",
        "currency": "EUR",
    },
    "IE": {
        "label": "IE",
        "amazon_domain": "amazon.co.uk",
        "apple_cc": "ie",
        "qobuz_locale": "ie-en",
        "currency": "EUR",
    },
    "CA": {
        "label": "CA",
        "amazon_domain": "amazon.ca",
        "apple_cc": "ca",
        "qobuz_locale": "ca-en",
        "currency": "CAD",
    },
    "AU": {
        "label": "AU",
        "amazon_domain": "amazon.com.au",
        "apple_cc": "au",
        "qobuz_locale": "au-en",
        "currency": "AUD",
    },
    "ES": {
        "label": "ES",
        "amazon_domain": "amazon.es",
        "apple_cc": "es",
        "qobuz_locale": "es-es",
        "currency": "EUR",
    },
    "IT": {
        "label": "IT",
        "amazon_domain": "amazon.it",
        "apple_cc": "it",
        "qobuz_locale": "it-it",
        "currency": "EUR",
    },
    "JP": {
        "label": "JP",
        "amazon_domain": "amazon.co.jp",
        "apple_cc": "jp",
        "qobuz_locale": "jp-ja",
        "currency": "JPY",
    },
    "SE": {
        "label": "SE",
        "amazon_domain": "amazon.se",
        "apple_cc": "se",
        "qobuz_locale": "se-en",
        "currency": "SEK",
    },
    "BR": {
        "label": "BR",
        "amazon_domain": "amazon.com.br",
        "apple_cc": "br",
        "qobuz_locale": "br-pt",
        "currency": "BRL",
    },
}


def detect_user_country_code() -> str:
    """Detect user's 2-letter ISO country code from Windows GeoID or OS locale (fallback: 'US')."""
    if sys.platform == "win32":
        try:
            from ctypes import wintypes

            k32 = ctypes.WinDLL("kernel32")
            k32.GetUserGeoID.argtypes = [wintypes.DWORD]
            k32.GetUserGeoID.restype = ctypes.c_long
            k32.GetGeoInfoW.argtypes = [ctypes.c_long, wintypes.DWORD, wintypes.LPWSTR, ctypes.c_int, wintypes.WORD]
            k32.GetGeoInfoW.restype = ctypes.c_int
            geoid = k32.GetUserGeoID(16)  # GEOCLASS_NATION = 16
            if geoid != -1:
                buf = ctypes.create_unicode_buffer(16)
                if k32.GetGeoInfoW(geoid, 4, buf, 16, 0) > 0:  # GEO_ISO2 = 4
                    cc = buf.value.strip().upper()
                    if len(cc) == 2 and cc.isalpha():
                        return cc
        except Exception:
            pass

    try:
        loc, _ = locale.getlocale()
        if loc:
            m = re.search(r"[_-]([A-Za-z]{2})\b", loc)
            if m:
                return m.group(1).upper()
    except Exception:
        pass
    return "US"


def get_region_config(country_code: Optional[str] = None) -> Tuple[str, dict]:
    """Return normalized (country_code, region_cfg) using detected OS country when omitted/invalid."""
    raw = (country_code or "").strip().upper()
    if raw == "UK":
        raw = "GB"
    cc = raw if (len(raw) == 2 and raw.isalpha()) else (detect_user_country_code() or "US")
    if cc == "UK":
        cc = "GB"
    cfg = SUPPORTED_REGIONS.get(cc)
    if cfg is not None:
        return cc, cfg
    return cc, {
        "label": cc,
        "amazon_domain": "amazon.com",
        "apple_cc": cc.lower(),
        "qobuz_locale": "us-en",
        "currency": "USD",
    }


STORE_PORTALS: List[Tuple[str, str, str]] = [
    ("Beatport", "https://www.beatport.com/search?q={q}", "Search Beatport (WAV/AIFF/MP3 club store)"),
    ("Spotify", "https://open.spotify.com/search/{q_path}", "Search Spotify (Web Player & catalog discovery)"),
    ("Amazon MP3", "https://www.{amazon_domain}/s?k={q}&i=digital-music", "Search localized Amazon Digital Music MP3 Store"),
    ("Apple iTunes", "https://music.apple.com/{apple_cc}/search?term={q}", "Search localized Apple Music / iTunes Store"),
    ("Bandcamp", "https://bandcamp.com/search?q={q}", "Search Bandcamp (WAV/FLAC/MP3 indie releases)"),
    ("Qobuz", "https://www.qobuz.com/{qobuz_locale}/search?q={q}", "Search localized Qobuz Download Store (Hi-Res WAV/FLAC/MP3)"),
    ("Juno", "https://www.juno.co.uk/search/?q%5Ball%5D%5B%5D={q}", "Search Juno Records (juno.co.uk — Juno Download shut down May 2026)"),
]


def build_store_search_url(
    store_name: str,
    query: str,
    country_code: Optional[str] = None,
) -> str:
    """Build a region-localized search URL for the requested online music store."""
    _cc, rcfg = get_region_config(country_code)
    clean_q = query.strip() or "minimal techno"
    encoded_q = urllib.parse.quote_plus(clean_q)
    encoded_path = urllib.parse.quote(clean_q, safe="")

    for name, tmpl, _tip in STORE_PORTALS:
        if name.lower() == store_name.lower():
            return tmpl.format(
                q=encoded_q,
                q_path=encoded_path,
                amazon_domain=rcfg["amazon_domain"],
                apple_cc=rcfg["apple_cc"],
                qobuz_locale=rcfg["qobuz_locale"],
            )
    return f"https://www.beatport.com/search?q={encoded_q}"


def search_itunes_store(
    query: str,
    limit: int = 25,
    country_code: Optional[str] = None,
    session: Optional[requests.Session] = None,
) -> List[StoreTrackResult]:
    """Query Apple's official free iTunes Search API localized to the user's region."""
    q = query.strip()
    if not q:
        return []
    _cc, rcfg = get_region_config(country_code)
    req_fn = session.get if session is not None else requests.get
    resp = req_fn(
        "https://itunes.apple.com/search",
        params={
            "term": q,
            "country": rcfg["apple_cc"],
            "media": "music",
            "entity": "song",
            "limit": limit,
        },
        timeout=8.0,
    )
    resp.raise_for_status()
    items = resp.json().get("results", [])
    results: List[StoreTrackResult] = []
    for it in items:
        preview = str(it.get("previewUrl") or "")
        price_val = it.get("trackPrice")
        currency = str(it.get("currency") or rcfg["currency"])
        price_str = f"{currency} {price_val:.2f}" if isinstance(price_val, (int, float)) and price_val >= 0 else "—"
        dur_ms = float(it.get("trackTimeMillis") or 0.0)
        results.append(
            StoreTrackResult(
                store="iTunes",
                title=str(it.get("trackName") or "Unknown Track"),
                artist=str(it.get("artistName") or "Unknown Artist"),
                album=str(it.get("collectionName") or ""),
                genre=str(it.get("primaryGenreName") or ""),
                price=price_str,
                duration_sec=dur_ms / 1000.0,
                preview_url=preview,
                store_url=str(it.get("trackViewUrl") or ""),
            )
        )
    return results


def download_preview_clip(
    track: StoreTrackResult,
    cache_dir: str,
    session: Optional[requests.Session] = None,
) -> str:
    """Download an official 30s store preview M4A clip to local cache for Deck A/B auditioning."""
    if not track.preview_url or not track.preview_url.lower().startswith(("https://", "http://")):
        raise ValueError("This track does not provide a valid audio preview URL.")
    os.makedirs(cache_dir, exist_ok=True)
    safe_name = re.sub(r'[\x00-\x1f<>:"/\\|?*]+', "_", f"{track.artist} - {track.title}").strip(" ._")[:80] or "preview"
    h = hashlib.sha1(track.preview_url.encode("utf-8")).hexdigest()[:8]
    url_path = urllib.parse.urlparse(track.preview_url).path.lower()
    ext = ".m4a" if url_path.endswith(".m4a") else (".mp3" if url_path.endswith(".mp3") else ".m4a")
    out_path = os.path.join(cache_dir, f"[Preview] {safe_name}_{h}{ext}")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 1024:
        return out_path

    req_fn = session.get if session is not None else requests.get
    resp = req_fn(track.preview_url, timeout=15.0)
    resp.raise_for_status()
    if len(resp.content) <= 1024:
        raise ValueError("Store returned an empty or invalid preview clip.")
    tmp_path = out_path + ".tmp"
    try:
        with open(tmp_path, "wb") as f:
            f.write(resp.content)
        os.replace(tmp_path, out_path)
    except Exception:
        try:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
        except OSError:
            pass
        raise
    return out_path


def detect_store_download_folders() -> List[Tuple[str, str]]:
    """Return existing local folders where Beatport/Amazon/iTunes/Qobuz/Bandcamp downloads land."""
    home = os.path.expanduser("~")
    candidates = [
        ("Downloads (Beatport / Qobuz / Bandcamp / Juno)", os.path.join(home, "Downloads")),
        ("Amazon Music Folder", os.path.join(home, "Music", "Amazon Music")),
        ("iTunes Media Folder", os.path.join(home, "Music", "iTunes", "iTunes Media", "Music")),
        ("Apple Music Folder", os.path.join(home, "Music", "Apple Music")),
        ("Windows Music Folder", os.path.join(home, "Music")),
    ]
    return [(label, path) for label, path in candidates if os.path.isdir(path)]
