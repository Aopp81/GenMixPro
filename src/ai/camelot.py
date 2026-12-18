"""Camelot Wheel harmonic compatibility & DJ set ordering optimizer."""

from __future__ import annotations

import math
import os
import re
from typing import List, Optional, Tuple

from ..models import TrackInfo


def parse_camelot(code: str) -> Optional[Tuple[int, str]]:
    """Parse Camelot string like '8A' or '11B' into (1..12, 'A'|'B'), or None if invalid."""
    m = re.match(r"^\s*(\d{1,2})\s*([AaBb])\s*$", code or "")
    if not m:
        return None
    num = int(m.group(1))
    if num < 1 or num > 12:
        return None
    return num, m.group(2).upper()


def camelot_compatibility(code_a: str, code_b: str) -> float:
    """Return harmonic compatibility score in [0.0, 1.0] between two Camelot keys."""
    pa = parse_camelot(code_a)
    pb = parse_camelot(code_b)
    if pa is None or pb is None:
        return 0.50  # Neutral when key is unknown/unanalyzed

    na, la = pa
    nb, lb = pb
    diff = abs(na - nb)
    dist = min(diff, 12 - diff)

    if dist == 0 and la == lb:
        return 1.00  # Exact key match
    if dist == 0 and la != lb:
        return 0.95  # Relative major/minor
    if dist == 1 and la == lb:
        return 0.92  # Adjacent fifth/fourth (classic harmonic mix)
    if dist == 2 and la == lb:
        return 0.78  # +2 energy boost mix
    if dist == 1 and la != lb:
        return 0.72  # Diagonal modal shift
    if dist == 3 and la == lb:
        return 0.55
    return max(0.15, 0.50 - 0.08 * dist)


def bpm_compatibility(bpm_a: float, bpm_b: float) -> float:
    """Return symmetric tempo compatibility score in [0.0, 1.0], accounting for half/double time."""
    if not (math.isfinite(bpm_a) and math.isfinite(bpm_b)) or bpm_a <= 1.0 or bpm_b <= 1.0:
        return 0.5
    # Symmetric log-ratio distance (invariant to swapping bpm_a and bpm_b!)
    ratios = [bpm_b / bpm_a, (bpm_b * 2.0) / bpm_a, (bpm_b * 0.5) / bpm_a]
    best_log = min(abs(math.log2(r)) for r in ratios)
    # Approximate percentage deviation symmetrically
    pct = (2.0 ** best_log - 1.0) * 100.0
    if pct <= 2.0:
        return 1.0
    if pct <= 6.0:
        return 0.90 - 0.03 * (pct - 2.0)
    if pct <= 12.0:
        return 0.78 - 0.04 * (pct - 6.0)
    return max(0.1, 0.54 - 0.02 * (pct - 12.0))


def transition_score(t1: TrackInfo, t2: TrackInfo) -> float:
    """Combined musical transition score between two analyzed tracks."""
    a1 = t1.analysis
    a2 = t2.analysis
    if a1 is None or a2 is None:
        return 0.5
    h = camelot_compatibility(a1.camelot, a2.camelot)
    b = bpm_compatibility(a1.bpm, a2.bpm)
    e_diff = abs(a1.energy - a2.energy)
    e_score = max(0.2, 1.0 - e_diff / 8.0)
    return 0.48 * h + 0.37 * b + 0.15 * e_score


def order_tracks_for_set(
    tracks: List[TrackInfo],
    arc: str = "minimal_flow",
    start_track_path: Optional[str] = None,
) -> List[TrackInfo]:
    """Order valid tracks into an optimal DJ set using harmonic + BPM + energy arc scoring."""
    pool = [t for t in tracks if not t.error]
    if len(pool) <= 1:
        return list(pool)

    n = len(pool)

    def _energy(t: TrackInfo) -> float:
        return t.analysis.energy if t.analysis else 5.0

    def _bpm(t: TrackInfo) -> float:
        return t.analysis.bpm if t.analysis else 124.0

    energies = [_energy(t) for t in pool]
    e_min, e_max = min(energies), max(energies)
    e_span = max(0.5, e_max - e_min)

    def _target_energy(pos_idx: int) -> float:
        p = pos_idx / max(1, n - 1)
        if arc == "ascending":
            return e_min + e_span * p
        elif arc == "peak_arc":
            if p <= 0.72:
                return e_min + e_span * (p / 0.72)
            tail = (p - 0.72) / 0.28
            return e_max - e_span * 0.55 * tail
        else:
            return e_min + e_span * (0.25 + 0.5 * p)

    ordered: List[TrackInfo] = []
    if start_track_path:
        norm_start = os.path.normcase(os.path.abspath(start_track_path))
        for t in pool:
            if os.path.normcase(os.path.abspath(t.path)) == norm_start:
                ordered.append(t)
                pool.remove(t)
                break

    if not ordered:
        if arc in ("ascending", "peak_arc"):
            pool.sort(key=lambda t: (_energy(t), _bpm(t)))
        else:
            pool.sort(key=lambda t: (_bpm(t), _energy(t)))
        ordered.append(pool.pop(0))

    arc_weight = 0.20 if arc == "minimal_flow" else 0.42
    while pool:
        prev = ordered[-1]
        pos_idx = len(ordered)
        tgt_e = _target_energy(pos_idx)
        best_t = pool[0]
        best_val = -1e9
        for cand in pool:
            trans = transition_score(prev, cand)
            e_fit = 1.0 - min(1.0, abs(_energy(cand) - tgt_e) / max(3.0, e_span))
            val = (1.0 - arc_weight) * trans + arc_weight * e_fit
            if val > best_val:
                best_val = val
                best_t = cand
        ordered.append(best_t)
        pool.remove(best_t)

    return ordered
