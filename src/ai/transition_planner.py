"""Smart Adaptive DJ Transition Planner driven by Bar-Aligned Musical Landscape Analysis.

Compares Outgoing Track A's tail landscape (bass/mid/vocal density, outro & breakdown windows)
against Incoming Track B's intro landscape (intro runway, buildup, first_drop_sec, vocal density),
along with Camelot harmonic compatibility and BPM delta, to select and customize the ideal DJ mixing
template (bass_swap, minimal_blend, filter_sweep, echo_out, or drop_cut) with phrase-aligned cues,
dynamic bass-swap timing, and automatic mid-band vocal clash carving.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

from ..models import TrackAnalysis, TrackSection
from .camelot import bpm_compatibility, camelot_compatibility


@dataclass
class TransitionPlan:
    style: str               # Resolved concrete style: bass_swap | filter_sweep | minimal_blend | echo_out | drop_cut
    bars: int                # Planned bars (4, 8, 16, or 32)
    cue_in_sec: float        # Bar-aligned cue point on incoming track B
    swap_point: float        # Normalized progress [0.28..0.72] where bass swap / cut lands
    mid_carve_depth: float   # 0.0 .. 0.55 extra mid EQ carve to avoid vocal/synth clash
    fx_type: str             # "Echo Delay" | "Hall Reverb"
    fx_amount: float         # Tailored wet amount [0.25 .. 0.65]
    reason: str              # Concise human-readable DJ rationale


def _fmt_mmss(sec: float) -> str:
    s = max(0, int(round(sec)))
    return f"{s // 60}:{s % 60:02d}"


def _snap_bars(bars: int) -> int:
    if bars >= 32:
        return 32
    if bars >= 16:
        return 16
    if bars >= 8:
        return 8
    return 4


def _bar_window_mean(arr: List[float], start_bar: int, end_bar: int, default: float = 0.5) -> float:
    if not arr:
        return default
    n = len(arr)
    i0 = max(0, min(n - 1, start_bar))
    i1 = max(i0 + 1, min(n, end_bar))
    seg = arr[i0:i1]
    return float(sum(seg) / len(seg)) if seg else default


def _octave_bpm_pct_diff(bpm_a: float, bpm_b: float) -> float:
    if not (math.isfinite(bpm_a) and math.isfinite(bpm_b)) or bpm_a <= 1.0 or bpm_b <= 1.0:
        return 0.0
    ratios = [bpm_b / bpm_a, (bpm_b * 2.0) / bpm_a, (bpm_b * 0.5) / bpm_a]
    best = min(ratios, key=lambda r: abs(math.log2(max(1e-4, r))))
    return abs(best - 1.0) * 100.0


def _synced_playback_rate(track_bpm: float, master_bpm: float) -> float:
    """Match DeckDSP.set_target_bpm octave-folded playback rate so file-time <-> wall-clock stays exact."""
    if not (math.isfinite(track_bpm) and math.isfinite(master_bpm)) or track_bpm <= 1.0 or master_bpm <= 1.0:
        return 1.0
    ratio = master_bpm / track_bpm
    while ratio > 1.45:
        ratio *= 0.5
    while ratio < 0.68:
        ratio *= 2.0
    return float(max(0.50, min(1.50, ratio)))


def summarize_landscape(an: Optional[TrackAnalysis]) -> str:
    """Build a compact human-readable landscape summary for tooltips & AI DJ logs."""
    if an is None or not an.sections:
        return ""
    parts: List[str] = []
    shown = 0
    for sec in an.sections:
        if shown >= 6:
            break
        lbl = sec.label.title()
        parts.append(f"{lbl} {_fmt_mmss(sec.start_sec)}")
        shown += 1
    if an.first_drop_sec > 2.0:
        parts.append(f"1st Drop {_fmt_mmss(an.first_drop_sec)}")
    return " · ".join(parts)


def _inspect_tail(an: Optional[TrackAnalysis], out_pos_sec: float) -> Tuple[float, float, float, bool, bool]:
    """Return (tail_low, tail_mid, tail_vocal, ends_in_breakdown, has_clean_outro) using Track A's native bar grid."""
    if an is None:
        return 0.65, 0.55, 0.30, False, False
    an_bpm = max(60.0, min(200.0, float(an.bpm) if math.isfinite(an.bpm) else 124.0))
    an_bar_sec = 4.0 * (60.0 / an_bpm)
    b_start = max(0, int(round((out_pos_sec - an.downbeat_offset) / max(0.5, an_bar_sec))))
    b_end = b_start + 12
    tail_low = _bar_window_mean(an.bar_low, b_start, b_end, default=0.65)
    tail_mid = _bar_window_mean(an.bar_mid, b_start, b_end, default=0.55)
    tail_vocal = _bar_window_mean(an.bar_vocal, b_start, b_end, default=0.30)

    ends_in_breakdown = False
    has_clean_outro = False
    for sec in an.sections:
        if sec.end_sec >= out_pos_sec and sec.start_sec <= out_pos_sec + an_bar_sec * 8.0:
            if sec.label == "breakdown" and sec.low_energy < 0.42:
                ends_in_breakdown = True
            elif sec.label == "outro":
                has_clean_outro = True
    if (not has_clean_outro and tail_low < 0.28) or tail_low < 0.12:
        ends_in_breakdown = True
    return tail_low, tail_mid, tail_vocal, ends_in_breakdown, has_clean_outro


def _inspect_intro(
    an: Optional[TrackAnalysis],
    start_sec_override: Optional[float] = None,
) -> Tuple[float, float, float, int, bool, float, float]:
    """Return (in_low, in_mid, in_vocal, intro_bars, has_buildup, next_drop_sec, in_bar_sec) on Track B's native grid."""
    if an is None:
        return 0.55, 0.45, 0.25, 8, False, 0.0, 2.0
    an_bpm = max(60.0, min(200.0, float(an.bpm) if math.isfinite(an.bpm) else 124.0))
    an_bar_sec = 4.0 * (60.0 / an_bpm)

    start_sec = float(start_sec_override) if start_sec_override is not None else an.mix_in_sec
    cue_bar = max(0, int(round((start_sec - an.downbeat_offset) / max(0.5, an_bar_sec))))

    if start_sec_override is not None:
        # User manually cued Track B: look for the next drop strictly ahead of user's cue (if any)
        next_drop = 0.0
        if an.first_drop_sec > start_sec + an_bar_sec:
            next_drop = an.first_drop_sec
        else:
            for sec in an.sections:
                if sec.label == "drop" and sec.start_sec > start_sec + an_bar_sec:
                    next_drop = sec.start_sec
                    break
        drop_bar = max(cue_bar, int(round((next_drop - an.downbeat_offset) / max(0.5, an_bar_sec)))) if next_drop > 0.0 else cue_bar
        intro_bars = max(0, drop_bar - cue_bar) if next_drop > 0.0 else 0
    else:
        next_drop = an.first_drop_sec
        drop_bar = max(cue_bar, int(round((next_drop - an.downbeat_offset) / max(0.5, an_bar_sec))))
        intro_bars = max(0, drop_bar - cue_bar)

    span_end = max(cue_bar + 8, min(cue_bar + 16, drop_bar))
    intro_low = _bar_window_mean(an.bar_low, cue_bar, span_end, default=0.55)
    intro_mid = _bar_window_mean(an.bar_mid, cue_bar, span_end, default=0.45)
    intro_vocal = _bar_window_mean(an.bar_vocal, cue_bar, span_end, default=0.25)

    # Only report buildup when a buildup actually leads into a drop strictly ahead of the entry cue!
    has_buildup = (
        next_drop > start_sec + an_bar_sec * 1.5
        and any(
            sec.label == "buildup"
            and sec.start_sec >= start_sec - an_bar_sec
            and sec.end_sec <= next_drop + an_bar_sec
            for sec in an.sections
        )
    )
    return intro_low, intro_mid, intro_vocal, intro_bars, has_buildup, next_drop, an_bar_sec


def plan_smart_transition(
    out_analysis: Optional[TrackAnalysis],
    in_analysis: Optional[TrackAnalysis],
    out_pos_sec: float,
    out_duration_sec: float,
    in_duration_sec: float,
    master_bpm: float,
    requested_style: str = "smart_auto",
    requested_bars: int = 16,
    fallback_fx_type: str = "Echo Delay",
    fallback_fx_amount: float = 0.45,
    in_pos_sec: Optional[float] = None,
    preserve_in_pos: bool = False,
    out_remaining_sec: Optional[float] = None,
    in_remaining_sec: Optional[float] = None,
) -> TransitionPlan:
    """Analyze both tracks' musical landscapes & compatibility to build an adaptive DJ transition plan."""
    bpm = max(70.0, float(master_bpm) if math.isfinite(master_bpm) else 124.0)
    bar_sec = 4.0 * (60.0 / bpm)

    # Harmonic & BPM compatibility
    if out_analysis is not None and in_analysis is not None:
        harm = camelot_compatibility(out_analysis.camelot, in_analysis.camelot)
        bpm_compat = bpm_compatibility(out_analysis.bpm, in_analysis.bpm)
        bpm_gap_pct = _octave_bpm_pct_diff(out_analysis.bpm, in_analysis.bpm)
        out_energy = out_analysis.energy
        in_energy = in_analysis.energy
    else:
        harm = 0.85
        bpm_compat = 0.90
        bpm_gap_pct = 0.0
        out_energy = 6.0
        in_energy = 6.0

    in_rate = _synced_playback_rate(in_analysis.bpm if in_analysis is not None else bpm, bpm)

    tail_low, tail_mid, tail_vocal, ends_in_breakdown, has_clean_outro = _inspect_tail(
        out_analysis, out_pos_sec
    )
    in_entry_override = float(in_pos_sec) if (preserve_in_pos and in_pos_sec is not None) else None
    intro_low, intro_mid, intro_vocal, intro_bars, in_has_buildup, next_drop_sec, in_bar_sec = _inspect_intro(
        in_analysis, start_sec_override=in_entry_override
    )

    # Vocal / mid-band clash score (drives extra mid EQ carving so two vocals/leads never fight!)
    vocal_overlap = min(1.0, (tail_vocal * 0.55 + intro_vocal * 0.45))
    mid_carve = 0.0
    if tail_vocal >= 0.42 and intro_vocal >= 0.35:
        mid_carve = min(0.55, 0.22 + 0.40 * vocal_overlap)
    elif harm < 0.72:
        mid_carve = 0.36
    elif tail_mid >= 0.65 and intro_mid >= 0.60:
        mid_carve = 0.22

    # Limit max bars to <=30% of shorter track AND actual remaining wall-clock runway when supplied!
    limiting_dur = min(max(8.0, out_duration_sec), max(8.0, in_duration_sec))
    max_prop_bars = max(4, _snap_bars(int((limiting_dur * 0.30) // bar_sec)))
    if out_remaining_sec is not None and math.isfinite(out_remaining_sec):
        rem_cap = max(2, int(max(0.8, out_remaining_sec - 0.35) // bar_sec))
        max_prop_bars = min(max_prop_bars, _snap_bars(rem_cap) if rem_cap >= 4 else rem_cap)
    if preserve_in_pos and in_remaining_sec is not None and math.isfinite(in_remaining_sec):
        in_cap = max(2, int(max(0.8, in_remaining_sec - 0.35) // bar_sec))
        max_prop_bars = min(max_prop_bars, _snap_bars(in_cap) if in_cap >= 4 else in_cap)

    fx_type = fallback_fx_type if fallback_fx_type in ("Echo Delay", "Hall Reverb") else "Echo Delay"
    fx_amount = float(max(0.20, min(0.65, fallback_fx_amount)))
    reasons: List[str] = []

    if requested_style == "smart_auto":
        # 1. Large BPM jump or outgoing track breaks down / thins out -> Echo-Out Wash
        if bpm_gap_pct > 8.5 or (ends_in_breakdown and tail_low < 0.34):
            style = "echo_out"
            bars = min(max_prop_bars, 8 if limiting_dur >= 90.0 else 4)
            fx_type = "Echo Delay"
            fx_amount = 0.56
            if bpm_gap_pct > 8.5:
                reasons.append(f"{bpm_gap_pct:.1f}% BPM jump → Echo-Out tempo handoff")
            else:
                reasons.append("outgoing breakdown tail → Echo-Out wash")

        # 2. Dense overlapping vocals/mids or clashing Camelot key -> Filter Sweep + Reverb
        elif (tail_vocal >= 0.52 and intro_vocal >= 0.42) or harm < 0.70:
            style = "filter_sweep"
            bars = min(max_prop_bars, 16 if (limiting_dur >= 140.0 and intro_bars >= 8) else 8)
            fx_type = "Hall Reverb"
            fx_amount = 0.46
            if harm < 0.70:
                reasons.append(f"key shift ({out_analysis.camelot if out_analysis else '?'}→{in_analysis.camelot if in_analysis else '?'}) → Filter Sweep + Reverb")
            else:
                reasons.append("dense mid/vocal overlap → Filter Sweep with mid-carve")

        # 3. Incoming buildup into high-energy drop on peak energy pair -> Buildup-to-Drop Cut
        elif (in_has_buildup and in_energy >= 7.0 and (intro_bars <= 8 or not has_clean_outro)) or (
            out_energy >= 7.4 and in_energy >= 7.4 and intro_bars <= 6 and not preserve_in_pos
        ):
            style = "drop_cut"
            bars = min(max_prop_bars, 4 if intro_bars <= 4 else 8)
            reasons.append("high-energy buildup/drop pair → Drop Cut onto downbeat")

        # 4. Clean percussive outro + spacious intro + harmonic & BPM lock -> Long Minimal Blend
        elif harm >= 0.85 and bpm_compat >= 0.85 and (has_clean_outro or tail_vocal < 0.44) and intro_bars >= 8:
            style = "minimal_blend"
            ideal_b = 32 if (intro_bars >= 24 and limiting_dur >= 240.0) else 16
            bars = min(max_prop_bars, ideal_b)
            reasons.append("harmonic + clean outro/intro runway → Long Minimal Blend")

        # 5. Club standard: Phrase-Locked Bass Swap
        else:
            style = "bass_swap"
            bars = min(max_prop_bars, 16 if (limiting_dur >= 120.0 and intro_bars >= 6) else 8)
            reasons.append("driving low-end match → Phrase-Locked Bass Swap")
    else:
        style = requested_style if requested_style in ("bass_swap", "filter_sweep", "minimal_blend", "echo_out", "drop_cut") else "bass_swap"
        bars = min(max_prop_bars, _snap_bars(max(4, int(requested_bars))))
        if style == "drop_cut":
            bars = min(bars, 4)
        reasons.append(f"manual {style.replace('_', ' ').title()}")

    # Phrase-aligned cue_in_sec (on Track B's NATIVE bar grid!) & dynamic swap_point
    if preserve_in_pos and in_pos_sec is not None:
        cue_in_sec = max(0.0, float(in_pos_sec))
    else:
        cue_in_sec = in_analysis.mix_in_sec if in_analysis is not None else 0.0
    swap_point = 0.50
    planned_dur_wall = bars * bar_sec
    planned_dur_in_file = max(0.5, planned_dur_wall * in_rate)

    if in_analysis is not None and next_drop_sec > cue_in_sec + in_bar_sec * 1.2:
        if style == "drop_cut":
            if not preserve_in_pos:
                target_cue = next_drop_sec - (0.75 * planned_dur_in_file)
                if target_cue >= 0.0:
                    snapped = round((target_cue - in_analysis.downbeat_offset) / in_bar_sec) * in_bar_sec + in_analysis.downbeat_offset
                    cue_in_sec = max(0.0, min(next_drop_sec - in_bar_sec, snapped))
            raw_sp = (next_drop_sec - cue_in_sec) / planned_dur_in_file
            if 0.55 <= raw_sp <= 0.85:
                swap_point = float(raw_sp)
                reasons.append(f"drop aligned @ {_fmt_mmss(next_drop_sec)}")
            else:
                swap_point = 0.75
        elif style in ("bass_swap", "minimal_blend"):
            rel_drop = next_drop_sec - cue_in_sec
            if 0.30 * planned_dur_in_file <= rel_drop <= 0.72 * planned_dur_in_file:
                swap_point = float(max(0.32, min(0.68, rel_drop / planned_dur_in_file)))
                reasons.append(f"bass swap locked to B drop ({_fmt_mmss(next_drop_sec)})")
            elif (not preserve_in_pos) and rel_drop > 0.72 * planned_dur_in_file:
                # Cue closer to B's drop on a native 4-bar (or 2-bar for 4-bar mixes) phrase boundary!
                target_cue = next_drop_sec - (0.50 * planned_dur_in_file)
                phrase_sec = in_bar_sec * (4.0 if bars >= 8 else 2.0)
                snapped = round((target_cue - in_analysis.downbeat_offset) / phrase_sec) * phrase_sec + in_analysis.downbeat_offset
                if 0.0 <= snapped < next_drop_sec - in_bar_sec * 1.5:
                    cue_in_sec = max(0.0, snapped)
                    swap_point = float(max(0.35, min(0.65, (next_drop_sec - cue_in_sec) / planned_dur_in_file)))
                    reasons.append(f"cued @ {_fmt_mmss(cue_in_sec)} to hit drop {_fmt_mmss(next_drop_sec)}")

    if mid_carve >= 0.25 and style != "drop_cut":
        reasons.append(f"mid-carve {int(round(mid_carve * 100))}%")

    if not preserve_in_pos:
        cue_in_sec = max(0.0, min(max(0.0, in_duration_sec - in_bar_sec * 2.0), cue_in_sec))

    return TransitionPlan(
        style=style,
        bars=bars,
        cue_in_sec=round(cue_in_sec, 3),
        swap_point=round(swap_point, 3),
        mid_carve_depth=round(mid_carve, 3),
        fx_type=fx_type,
        fx_amount=round(fx_amount, 3),
        reason="; ".join(reasons),
    )
