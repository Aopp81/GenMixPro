"""Hardened Real-Time AI Auto-Mix Engine:
- Async pre-loading of next queued track onto idle deck
- Bar-quantized downbeat-aligned transitions & gradual post-mix native BPM glide
- Safe handling of load failures (zero retry storm), idle/both-playing decks, and EOF recovery
- Clean FX teardown on manual stop/takeover & live countdown reporting
"""

from __future__ import annotations

import copy
import os
from typing import Callable, List, Optional

from ..audio.mixer_engine import MixerEngine
from ..models import AutoMixItem, TrackInfo
from .transition_planner import TransitionPlan, plan_smart_transition


VALID_STYLES = {"smart_auto", "bass_swap", "filter_sweep", "minimal_blend", "echo_out", "drop_cut"}


def _smoothstep(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return t * t * (3.0 - 2.0 * t)


def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * max(0.0, min(1.0, t))


class AutoMixEngine:
    """Drives MixerEngine automatically through a queue of WAV tracks with bar-aligned transitions."""

    def __init__(
        self,
        mixer: MixerEngine,
        load_track_fn: Callable[[str, str], bool],
        log_fn: Optional[Callable[[str], None]] = None,
        preload_track_fn: Optional[Callable[[str, str], None]] = None,
    ) -> None:
        self.mixer = mixer
        self._load_track_fn = load_track_fn
        self._preload_track_fn = preload_track_fn
        self._log_fn = log_fn or (lambda _msg: None)

        self.enabled: bool = False
        self.loop_queue: bool = True
        self.default_style: str = "smart_auto"
        self.default_bars: int = 16
        self.glide_to_native_bpm: bool = True

        self.queue: List[AutoMixItem] = []
        self.active_deck_id: str = "A"

        # Transition state
        self.in_transition: bool = False
        self.transition_progress: float = 0.0
        self.transition_duration: float = 16.0
        self.current_item: Optional[AutoMixItem] = None
        self.active_plan: Optional[TransitionPlan] = None
        self.out_deck_id: str = "A"
        self.in_deck_id: str = "B"
        self._out_start_fader: float = 1.0
        self._in_start_fader: float = 0.0
        self._in_start_eq_low: float = -0.95
        self._in_start_filter: float = -0.68
        self._fx_engaged: bool = False
        self._preloaded_for: Optional[tuple[str, str]] = None  # (deck_id, norm_path)
        self._solo_elapsed_sec: float = 999.0  # Seconds active deck has played solo since last transition

        self.library_lookup: dict[str, TrackInfo] = {}

    def _log(self, msg: str) -> None:
        self._log_fn(msg)

    def set_queue(self, items: List[AutoMixItem]) -> None:
        self.queue = list(items)
        self._preloaded_for = None

    def add_to_queue(self, item: AutoMixItem) -> None:
        self.queue.append(item)

    def insert_next(self, item: AutoMixItem, target_deck_id: Optional[str] = None) -> None:
        """Insert `item` at the front (next in line) of the AI queue, deduplicating & locking preloader."""
        norm = os.path.normcase(os.path.abspath(item.track_path))
        self.queue = [
            q for q in self.queue
            if os.path.normcase(os.path.abspath(q.track_path)) != norm
        ]
        self.queue.insert(0, item)
        if target_deck_id and target_deck_id.upper() != self.active_deck_id.upper():
            self._preloaded_for = (target_deck_id.upper(), norm)
        else:
            self._preloaded_for = None

    def next_playable_item(self) -> Optional[AutoMixItem]:
        """Return the first queued item that is not a duplicate of the currently active deck."""
        return next(
            (q for q in self.queue if not self._deck_has_path(self.active_deck_id, q.track_path)),
            None,
        )

    def clear_queue(self) -> None:
        self.queue.clear()
        self._preloaded_for = None

    def _deck_has_path(self, deck_id: str, path: str) -> bool:
        d = self.mixer.get_deck(deck_id)
        if not d.is_loaded or not d.track:
            return False
        return os.path.normcase(os.path.abspath(d.track.path)) == os.path.normcase(os.path.abspath(path))

    def start(self) -> None:
        """Enable Auto-Mix cleanly using vertical Channel Faders (Crossfader stays centered!)."""
        self.enabled = True
        da, db = self.mixer.deck_a, self.mixer.deck_b
        # Center crossfader so vertical channel faders visibly represent live deck levels!
        self.mixer.crossfader = 0.0

        if da.playing and not db.playing:
            self.active_deck_id = "A"
            self.mixer.set_master_deck("A")
            self._solo_elapsed_sec = 999.0
            da.fader = 1.0
            db.fader = 0.0
            self._log("AI Auto-Mix armed — monitoring Deck A (Channel Fader mixing active).")
            return
        if db.playing and not da.playing:
            self.active_deck_id = "B"
            self.mixer.set_master_deck("B")
            self._solo_elapsed_sec = 999.0
            db.fader = 1.0
            da.fader = 0.0
            self._log("AI Auto-Mix armed — monitoring Deck B (Channel Fader mixing active).")
            return
        if da.playing and db.playing:
            self.active_deck_id = "A" if da.fader >= db.fader else "B"
            self.mixer.set_master_deck(self.active_deck_id)
            self._solo_elapsed_sec = 999.0
            self._log(f"AI Auto-Mix armed — following Master Deck {self.active_deck_id}.")
            return

        # Neither deck playing: start loaded deck or pop first valid item from queue
        if da.is_loaded:
            self.active_deck_id = "A"
            self.mixer.set_master_deck("A")
            self._reset_deck_controls("A", fader=1.0)
            self._solo_elapsed_sec = 0.0
            db.fader = 0.0
            da.play()
            self._log(f"AI Auto-Mix started playback on Deck A ({da.track.title if da.track else ''}).")
        elif db.is_loaded:
            self.active_deck_id = "B"
            self.mixer.set_master_deck("B")
            self._reset_deck_controls("B", fader=1.0)
            self._solo_elapsed_sec = 0.0
            da.fader = 0.0
            db.play()
            self._log(f"AI Auto-Mix started playback on Deck B ({db.track.title if db.track else ''}).")
        elif self.queue:
            self._start_next_from_idle("A")
        else:
            self.enabled = False
            self._log("AI Auto-Mix: Add tracks to the Auto-Mix Queue or load a deck first.")

    def _start_next_from_idle(self, deck_id: str, avoid_path: Optional[str] = None) -> bool:
        """Load and play the next valid queued track directly when no audio is playing."""
        avoid_norm = os.path.normcase(os.path.abspath(avoid_path)) if avoid_path else ""
        attempts = len(self.queue)
        for _ in range(attempts):
            if not self.queue:
                break
            item = self.queue.pop(0)
            if avoid_norm and os.path.normcase(os.path.abspath(item.track_path)) == avoid_norm and len(self.queue) >= 1:
                if self.loop_queue:
                    self.queue.append(item)
                continue
            ok = self._deck_has_path(deck_id, item.track_path) or self._load_track_fn(deck_id, item.track_path)
            if ok:
                if self.loop_queue:
                    self.queue.append(item)
                d = self.mixer.get_deck(deck_id)
                other = self.mixer.get_other_deck(deck_id)
                self.active_deck_id = deck_id
                self.mixer.set_master_deck(deck_id)
                self.mixer.crossfader = 0.0
                self._reset_deck_controls(deck_id, fader=1.0)
                other.fader = 0.0
                d.loop_active = False
                d.pitch_percent = 0.0
                d.sync_enabled = False
                d.phase_nudge = 0.0
                d.clear_user_positioned()
                if d.track and d.track.analysis:
                    d.seek_seconds(d.track.analysis.mix_in_sec)
                else:
                    d.seek_seconds(0.0)
                self._solo_elapsed_sec = 0.0
                self._preloaded_for = None
                d.play()
                self._log(f"AI Auto-Mix started '{item.title}' on Deck {deck_id}.")
                return True
            else:
                self._log(f"Skipped unreadable queued track: {item.title}")
        self.enabled = False
        self._log("AI Auto-Mix disarmed — no playable tracks remaining in queue.")
        return False

    def stop(self) -> None:
        """Disengage Auto-Mix gracefully & turn off any Auto-Mix temporary FX for clean manual takeover."""
        self.enabled = False
        self._preloaded_for = None
        if self._fx_engaged:
            fx = self.mixer.fx1 if self.out_deck_id == "A" else self.mixer.fx2
            fx.enabled = False
            self._fx_engaged = False
        if self.in_transition:
            in_deck = self.mixer.get_deck(self.in_deck_id)
            in_deck.sync_enabled = False
            in_deck.phase_nudge = 0.0
            self.in_transition = False
            self.transition_progress = 0.0
            self.current_item = None
            self.active_plan = None
            self._log("AI Auto-Mix paused — manual DJ takeover active.")
        else:
            self.current_item = None
            self.active_plan = None
            self._log("AI Auto-Mix stopped.")

    def trigger_transition_now(
        self,
        style_override: Optional[str] = None,
        bars_override: Optional[int] = None,
        allow_deck_fallback: bool = True,
    ) -> bool:
        """Immediately initiate a beat-matched transition (handling idle, both-playing, & failed loads safely)."""
        if self.in_transition:
            self._log("A transition is already in progress.")
            return False

        da, db = self.mixer.deck_a, self.mixer.deck_b

        # Case 1: Neither deck is playing -> start cleanly instead of fading from silence!
        if not da.playing and not db.playing:
            if self.queue:
                return self._start_next_from_idle("A")
            if da.is_loaded:
                self.active_deck_id = "A"
                self.mixer.set_master_deck("A")
                self.mixer.crossfader = 0.0
                self._reset_deck_controls("A", fader=1.0)
                self._solo_elapsed_sec = 0.0
                db.fader = 0.0
                da.play()
                self._log("Started Deck A playback.")
                return True
            if db.is_loaded:
                self.active_deck_id = "B"
                self.mixer.set_master_deck("B")
                self.mixer.crossfader = 0.0
                self._reset_deck_controls("B", fader=1.0)
                self._solo_elapsed_sec = 0.0
                da.fader = 0.0
                db.play()
                self._log("Started Deck B playback.")
                return True
            self._log("No tracks loaded or queued to mix.")
            return False

        # Determine outgoing vs incoming deck
        if da.playing and not db.playing:
            self.active_deck_id = "A"
        elif db.playing and not da.playing:
            self.active_deck_id = "B"
        else:
            self.active_deck_id = "A" if da.fader >= db.fader else "B"

        self.out_deck_id = self.active_deck_id
        self.in_deck_id = "B" if self.out_deck_id == "A" else "A"
        out_deck = self.mixer.get_deck(self.out_deck_id)
        in_deck = self.mixer.get_deck(self.in_deck_id)

        # Case 2: Both decks already playing -> mix into opposite playing deck & rotate queue cleanly!
        if da.playing and db.playing:
            in_rem_wall = max(0.0, in_deck.duration_sec - in_deck.position_sec) / max(0.35, in_deck.playback_rate)
            if in_rem_wall < 1.2:
                self._log("Incoming playing deck is too close to end-of-track to start a mix.")
                return False
            item: Optional[AutoMixItem] = None
            if in_deck.track is not None:
                in_norm = os.path.normcase(os.path.abspath(in_deck.track.path))
                match_idx = next(
                    (i for i, q in enumerate(self.queue) if os.path.normcase(os.path.abspath(q.track_path)) == in_norm),
                    None,
                )
                if match_idx is not None:
                    cand = self.queue.pop(match_idx)
                    if self.loop_queue:
                        self.queue.append(cand)
                    item = copy.copy(cand)
            if item is None:
                item = AutoMixItem(
                    track_path=in_deck.track.path if in_deck.track else "",
                    title=in_deck.track.title if in_deck.track else f"Deck {self.in_deck_id}",
                    style=self.default_style,
                    bars=self.default_bars,
                )
            if style_override and style_override in VALID_STYLES:
                item.style = style_override
            elif item.style not in VALID_STYLES:
                item.style = "bass_swap"
            if bars_override:
                item.bars = int(bars_override)
            self._preloaded_for = None
            self.current_item = item
            self._begin_transition(out_deck, in_deck, item, already_playing=True, preserve_in_pos=True)
            return True

        # Case 3: Honor user-cued incoming deck when user manually moved its playhead and clicked Mix Now!
        chosen_item: Optional[AutoMixItem] = None
        preserve_in_pos = False
        if (
            allow_deck_fallback
            and in_deck.is_loaded
            and in_deck.user_positioned
            and in_deck.track is not None
            and not (out_deck.track and self._deck_has_path(self.out_deck_id, in_deck.track.path))
        ):
            in_norm = os.path.normcase(os.path.abspath(in_deck.track.path))
            match_idx = next(
                (i for i, q in enumerate(self.queue) if os.path.normcase(os.path.abspath(q.track_path)) == in_norm),
                None,
            )
            if match_idx is not None:
                cand = self.queue.pop(match_idx)
                if self.loop_queue:
                    self.queue.append(cand)
                chosen_item = copy.copy(cand)
            else:
                chosen_item = AutoMixItem(
                    track_path=in_deck.track.path,
                    title=in_deck.track.title,
                    style=self.default_style,
                    bars=self.default_bars,
                )
            preserve_in_pos = True

        # Case 4: Pull next valid track from queue (skipping failed loads & avoiding 1-track self-mix!)
        if chosen_item is None and self.queue:
            attempts = len(self.queue)
            for _ in range(attempts):
                if not self.queue:
                    break
                cand = self.queue.pop(0)
                # Avoid mixing a track into itself if other tracks exist or queue has only 1 track
                if out_deck.track and self._deck_has_path(self.out_deck_id, cand.track_path):
                    if len(self.queue) >= 1:
                        if self.loop_queue:
                            self.queue.append(cand)
                        continue
                    elif self.loop_queue:
                        # Single-track queue matching active deck: disarm so tick() doesn't spam at 30 Hz!
                        self.queue.append(cand)
                        self.enabled = False
                        self._log("Only 1 track in queue (already playing) — Auto-Mix disarmed; add another track to mix.")
                        return False
                    else:
                        # Non-looping duplicate of currently playing track: skip instead of self-mixing!
                        continue

                # Use preloaded deck instantaneously if already loaded, otherwise load now
                already_on_deck = self._deck_has_path(self.in_deck_id, cand.track_path)
                ok = already_on_deck or self._load_track_fn(self.in_deck_id, cand.track_path)
                if ok:
                    if already_on_deck and in_deck.user_positioned:
                        preserve_in_pos = True
                    if self.loop_queue:
                        self.queue.append(cand)
                    chosen_item = copy.copy(cand)  # Copy so one-off overrides don't mutate queue item!
                    break
                else:
                    self._log(f"Skipped unreadable queued track: {cand.title}")
            if chosen_item is None:
                self.enabled = False
                self._log("Auto-Mix disarmed — no readable tracks available in queue.")
                return False
        elif chosen_item is None and allow_deck_fallback and in_deck.is_loaded:
            chosen_item = AutoMixItem(
                track_path=in_deck.track.path if in_deck.track else "",
                title=in_deck.track.title if in_deck.track else f"Deck {self.in_deck_id}",
                style=self.default_style,
                bars=self.default_bars,
            )
            preserve_in_pos = bool(in_deck.user_positioned)
        elif chosen_item is None:
            if not allow_deck_fallback:
                self.enabled = False
                self._log("Auto-Mix queue finished — Auto-Mix disarmed.")
            else:
                self._log("No next track in Auto-Mix Queue or opposite deck.")
            return False

        if style_override and style_override in VALID_STYLES:
            chosen_item.style = style_override
        elif chosen_item.style not in VALID_STYLES:
            chosen_item.style = "bass_swap"
        if bars_override:
            chosen_item.bars = int(bars_override)

        self._preloaded_for = None
        self.current_item = chosen_item
        self._begin_transition(out_deck, in_deck, chosen_item, already_playing=False, preserve_in_pos=preserve_in_pos)
        return True

    def _reset_deck_controls(self, deck_id: str, fader: Optional[float] = 1.0) -> None:
        d = self.mixer.get_deck(deck_id)
        d.eq_low = 0.0
        d.eq_mid = 0.0
        d.eq_high = 0.0
        d.kill_low = False
        d.kill_mid = False
        d.kill_high = False
        d.filter_val = 0.0
        if fader is not None:
            d.fader = fader

    @staticmethod
    def _snap_bars(bars: int) -> int:
        if bars >= 32:
            return 32
        if bars >= 16:
            return 16
        if bars >= 8:
            return 8
        if bars >= 4:
            return 4
        return max(2, bars)

    def _effective_bars_for_duration(self, requested_bars: int, style: str, track_dur_sec: float, bpm: float) -> int:
        """Keep transitions proportional (<= 30% of track length) so tracks get real solo playback!"""
        bar_sec = 4.0 * (60.0 / max(70.0, bpm))
        req = max(2, min(32, int(requested_bars)))
        if style == "drop_cut":
            req = min(req, 4)
        # Never let a transition consume more than 30% of the track (prevents back-to-back chain mixing!)
        max_prop_bars = max(2, int((max(8.0, track_dur_sec) * 0.30) // bar_sec))
        return self._snap_bars(min(req, max_prop_bars))

    def _begin_transition(
        self,
        out_deck,
        in_deck,
        item: AutoMixItem,
        already_playing: bool = False,
        preserve_in_pos: bool = False,
    ) -> None:
        self.mixer.set_master_deck(self.out_deck_id)
        self.mixer.sync_deck(self.in_deck_id, align_phase=False)

        bpm = max(70.0, self.mixer.master_bpm)
        bar_sec = 4.0 * (60.0 / bpm)

        # Compute real wall-clock remaining time (accounting for playback_rate!) BEFORE planning!
        out_rate = max(0.35, out_deck.playback_rate)
        in_rate = max(0.35, in_deck.playback_rate)
        actual_rem_out = max(0.0, out_deck.duration_sec - out_deck.position_sec) / out_rate
        in_rem_from_cur = max(0.0, in_deck.duration_sec - in_deck.position_sec) / in_rate

        # If user cued in_deck too close to EOF (< 1.5 bars / 2s), fall back cleanly to planned cue_in_sec!
        want_preserve = already_playing or preserve_in_pos or in_deck.user_positioned
        min_in_runway = max(2.0, bar_sec * 1.5)
        if not already_playing and want_preserve and in_rem_from_cur < min_in_runway:
            want_preserve = False

        out_an = out_deck.track.analysis if out_deck.track else None
        in_an = in_deck.track.analysis if in_deck.track else None
        plan = plan_smart_transition(
            out_analysis=out_an,
            in_analysis=in_an,
            out_pos_sec=out_deck.position_sec,
            out_duration_sec=out_deck.duration_sec,
            in_duration_sec=in_deck.duration_sec,
            master_bpm=bpm,
            requested_style=item.style if item.style in VALID_STYLES else self.default_style,
            requested_bars=item.bars,
            fallback_fx_type=item.fx_type,
            fallback_fx_amount=item.fx_amount,
            in_pos_sec=in_deck.position_sec if want_preserve else None,
            preserve_in_pos=want_preserve,
            out_remaining_sec=actual_rem_out,
            in_remaining_sec=in_rem_from_cur if want_preserve else None,
        )
        self.active_plan = plan

        used_user_cue = False
        resolved_style = plan.style
        self.transition_progress = 0.0
        self.in_transition = True
        self._fx_engaged = False
        self._out_start_fader = max(0.25, float(out_deck.fader))
        # Center crossfader so vertical channel faders visibly drive the mix!
        self.mixer.crossfader = 0.0

        if not already_playing:
            in_deck.loop_active = False
            if want_preserve:
                used_user_cue = True
            else:
                in_deck.seek_seconds(plan.cue_in_sec)
            in_deck.clear_user_positioned()
            # Prepare muted/EQ-cut controls BEFORE atomic synced start so zero un-EQ'd burst can leak!
            self._reset_deck_controls(self.in_deck_id, fader=0.0)
            self._in_start_fader = 0.0
            self._in_start_eq_low = -0.95 if resolved_style != "minimal_blend" else -0.90
            self._in_start_filter = -0.68
            if resolved_style in ("bass_swap", "minimal_blend"):
                in_deck.eq_low = self._in_start_eq_low
            elif resolved_style == "filter_sweep":
                in_deck.filter_val = self._in_start_filter
            elif resolved_style == "drop_cut":
                in_deck.eq_low = -0.95
            # Atomically align Beat-1/kick phase to Master's exact audio-thread position and start (0.0 ms slip!)
            self.mixer.start_synced_deck(self.in_deck_id, self.out_deck_id, align_bar=(not used_user_cue))
        else:
            in_deck.clear_user_positioned()
            # Preserve already-playing incoming deck's current levels instead of slamming it to 0%!
            self._in_start_fader = float(in_deck.fader)
            self._in_start_eq_low = float(in_deck.eq_low)
            self._in_start_filter = float(in_deck.filter_val)

        in_rate = max(0.35, in_deck.playback_rate)
        actual_rem_in = max(0.0, in_deck.duration_sec - in_deck.position_sec) / in_rate
        safe_rem = max(0.8, min(actual_rem_out, actual_rem_in) - 0.35)
        max_fit_bars = max(1, int(safe_rem // bar_sec))
        actual_bars = min(plan.bars, max_fit_bars)
        if actual_bars >= 2:
            actual_bars = self._snap_bars(actual_bars)

        self.transition_duration = max(0.8, min(actual_bars * bar_sec, safe_rem))
        # Re-align swap_point if actual duration was trimmed below plan.bars * bar_sec
        if in_an is not None and plan.style in ("bass_swap", "minimal_blend") and in_an.first_drop_sec > in_deck.position_sec:
            rel_file = in_an.first_drop_sec - in_deck.position_sec
            dur_in_file = max(0.5, self.transition_duration * in_rate)
            if 0.28 * dur_in_file <= rel_file <= 0.72 * dur_in_file:
                plan.swap_point = round(float(max(0.32, min(0.68, rel_file / dur_in_file))), 3)

        mode_tag = "Smart Plan" if item.style == "smart_auto" else "AI Transition"
        cue_note = (
            f" [from user cue {int(in_deck.position_sec // 60)}:{int(in_deck.position_sec % 60):02d}]"
            if used_user_cue
            else ""
        )
        self._log(
            f"{mode_tag} [{resolved_style.replace('_', ' ').title()}] "
            f"Deck {self.out_deck_id} → Deck {self.in_deck_id} ('{item.title}'{cue_note}, "
            f"{actual_bars} bars / {self.transition_duration:.1f}s) — {plan.reason}"
        )

    def _compute_trigger_sec(self, active) -> float:
        next_item = self.next_playable_item()
        req_bars = next_item.bars if next_item else self.default_bars
        next_style = next_item.style if next_item else self.default_style
        bpm = max(70.0, active.effective_bpm)

        eff_bars = self._effective_bars_for_duration(req_bars, next_style, active.duration_sec, bpm)
        planned_dur_file = eff_bars * 4.0 * (60.0 / bpm) * max(0.35, active.playback_rate)

        # Default mix-out near the end of the track (leaving full transition + 1.5s safety margin)
        latest_trigger = max(4.0, active.duration_sec - planned_dur_file - 1.5 * max(0.35, active.playback_rate))
        trigger_sec = latest_trigger

        # Honor detected musical mix_out_sec only if it lies in the final 35% of the track
        if active.track and active.track.analysis and active.track.analysis.mix_out_sec > 4.0:
            an_out = active.track.analysis.mix_out_sec
            earliest_ok = active.duration_sec * 0.65
            if earliest_ok <= an_out <= latest_trigger:
                trigger_sec = an_out

        return trigger_sec

    def seconds_until_next_mix(self) -> Optional[float]:
        """Return estimated wall-clock seconds until next automatic mix trigger, or None if idle."""
        if not self.enabled or self.in_transition or self.next_playable_item() is None:
            return None
        active = self.mixer.get_deck(self.active_deck_id)
        if not active.is_loaded or not active.playing:
            return None
        rate = max(0.35, active.playback_rate)
        trig = self._compute_trigger_sec(active)
        rem_trig = max(0.0, trig - active.position_sec) / rate
        min_solo = min(12.0, max(5.0, (active.duration_sec / rate) * 0.25))
        rem_solo = max(0.0, min_solo - self._solo_elapsed_sec)
        near_eof = max(0.0, max(2.0, active.duration_sec - 5.0 * rate) - active.position_sec) / rate
        return min(max(rem_trig, rem_solo), max(rem_trig, near_eof))

    def tick(self, dt_sec: float) -> None:
        """Advance AI Auto-Mix automation by actual monotonic `dt_sec`."""
        dt_sec = max(0.001, min(0.25, float(dt_sec)))

        if self.in_transition:
            self._step_transition(dt_sec)
            return

        if not self.enabled:
            return

        active = self.mixer.get_deck(self.active_deck_id)
        other_id = "B" if self.active_deck_id == "A" else "A"
        other = self.mixer.get_deck(other_id)

        # Follow manually started opposite deck if active deck was paused
        if not active.playing and other.is_loaded and other.playing:
            self.active_deck_id = other_id
            active, other = other, active
            other_id = "B" if self.active_deck_id == "A" else "A"

        # Gentle native-BPM glide after transition so ascending-BPM sets naturally climb!
        if self.glide_to_native_bpm and active.is_loaded and active.playing and abs(active.pitch_percent) > 0.05:
            step = 0.20 * dt_sec  # ~0.2% per second (imperceptibly smooth!)
            if active.pitch_percent > 0:
                active.pitch_percent = max(0.0, active.pitch_percent - step)
            else:
                active.pitch_percent = min(0.0, active.pitch_percent + step)

        # EOF Recovery: if active track finished while Auto-Mix is armed, advance cleanly!
        if active.is_loaded and not active.playing and active.position_sec >= active.duration_sec - 0.15:
            if self.queue and not other.playing:
                self._start_next_from_idle(other_id, avoid_path=active.track.path if active.track else None)
            elif not self.queue:
                self.enabled = False
                self._log("Auto-Mix queue finished — Auto-Mix disarmed.")
            return

        if not active.is_loaded or not active.playing:
            return

        self._solo_elapsed_sec += dt_sec
        trigger_sec = self._compute_trigger_sec(active)
        idle_id = other_id

        # Pre-load next non-duplicate queued track asynchronously ~12 seconds before mix-out (only if idle deck not playing!)
        if (
            self._preload_track_fn is not None
            and self.queue
            and not other.playing
            and active.position_sec >= max(0.5, trigger_sec - 12.0)
        ):
            nxt = next(
                (q for q in self.queue if not self._deck_has_path(self.active_deck_id, q.track_path)),
                None,
            )
            if nxt is not None:
                norm = os.path.normcase(os.path.abspath(nxt.track_path))
                if self._preloaded_for != (idle_id, norm) and not self._deck_has_path(idle_id, nxt.track_path):
                    self._preloaded_for = (idle_id, norm)
                    self._preload_track_fn(idle_id, nxt.track_path)

        # Guarantee minimum solo cooldown after a transition completes so tracks never chain-mix!
        min_solo = min(12.0, max(5.0, active.duration_sec * 0.25))
        near_eof = active.position_sec >= max(2.0, active.duration_sec - 5.0)
        if active.position_sec >= trigger_sec and (self._solo_elapsed_sec >= min_solo or near_eof):
            if self.queue:
                self.trigger_transition_now(allow_deck_fallback=False)
            else:
                self.enabled = False
                self._log("Auto-Mix queue finished — Auto-Mix disarmed.")

    def _abort_transition_on_user_stop(self, stopped_deck_id: str) -> None:
        """Unengage Auto-Mix cleanly when the user manually pauses/stops a deck mid-transition."""
        out_deck = self.mixer.get_deck(self.out_deck_id)
        in_deck = self.mixer.get_deck(self.in_deck_id)

        if self._fx_engaged:
            fx = self.mixer.fx1 if self.out_deck_id == "A" else self.mixer.fx2
            fx.enabled = False
            self._fx_engaged = False

        in_deck.sync_enabled = False
        in_deck.phase_nudge = 0.0
        out_deck.sync_enabled = False
        out_deck.phase_nudge = 0.0

        # Always reset EQ/filter on BOTH decks so neither deck is ever left bass-killed or filtered!
        if stopped_deck_id == self.in_deck_id:
            self._reset_deck_controls(self.in_deck_id, fader=0.0)
            if out_deck.playing:
                self._reset_deck_controls(self.out_deck_id, fader=max(0.85, self._out_start_fader))
                self.active_deck_id = self.out_deck_id
                self.mixer.set_master_deck(self.out_deck_id)
            else:
                self._reset_deck_controls(self.out_deck_id, fader=1.0)
        else:
            self._reset_deck_controls(self.out_deck_id, fader=0.0)
            if in_deck.playing:
                self._reset_deck_controls(self.in_deck_id, fader=1.0)
                self.active_deck_id = self.in_deck_id
                self.mixer.set_master_deck(self.in_deck_id)
            else:
                self._reset_deck_controls(self.in_deck_id, fader=1.0)

        self.in_transition = False
        self.transition_progress = 0.0
        self.current_item = None
        self.active_plan = None
        self.enabled = False
        self._preloaded_for = None
        self._log(f"Deck {stopped_deck_id} stopped during active mix — Auto-Mix disengaged.")

    def _step_transition(self, dt_sec: float) -> None:
        out_deck = self.mixer.get_deck(self.out_deck_id)
        in_deck = self.mixer.get_deck(self.in_deck_id)
        item = self.current_item
        plan = self.active_plan

        out_at_eof = (not out_deck.playing) and (out_deck.position_sec >= max(0.0, out_deck.duration_sec - 0.30))
        in_at_eof = (not in_deck.playing) and (in_deck.position_sec >= max(0.0, in_deck.duration_sec - 0.30))

        # Handle natural EOF on incoming deck cleanly (don't leave broken EQ/FX)
        if in_at_eof:
            if out_deck.playing:
                if self._fx_engaged:
                    fx = self.mixer.fx1 if self.out_deck_id == "A" else self.mixer.fx2
                    fx.enabled = False
                    self._fx_engaged = False
                self._reset_deck_controls(self.in_deck_id, fader=0.0)
                self._reset_deck_controls(self.out_deck_id, fader=max(0.85, self._out_start_fader))
                in_deck.sync_enabled = False
                in_deck.phase_nudge = 0.0
                self.active_deck_id = self.out_deck_id
                self.mixer.set_master_deck(self.out_deck_id)
                self.in_transition = False
                self.transition_progress = 0.0
                self.current_item = None
                self.active_plan = None
                self._log(f"Incoming Deck {self.in_deck_id} reached end-of-track — keeping Deck {self.out_deck_id} live.")
            else:
                self._finish_transition()
            return

        # If the user manually stopped/paused either deck mid-transition, immediately unengage Auto-Mix!
        if not in_deck.playing:
            self._abort_transition_on_user_stop(self.in_deck_id)
            return
        if not out_deck.playing and not out_at_eof:
            self._abort_transition_on_user_stop(self.out_deck_id)
            return

        # Finish cleanly before touching FX/EQ if outgoing deck naturally reached EOF while incoming is playing
        if out_at_eof and in_deck.playing:
            self._finish_transition()
            return

        style = (
            plan.style
            if plan is not None
            else (item.style if (item and item.style in VALID_STYLES and item.style != "smart_auto") else "bass_swap")
        )
        sp = plan.swap_point if plan is not None else 0.50
        carve = plan.mid_carve_depth if plan is not None else 0.0

        self.transition_progress += dt_sec / max(0.5, self.transition_duration)
        p = min(1.0, self.transition_progress)

        # Keep crossfader centered and visibly slide the vertical Channel Faders!
        self.mixer.crossfader = 0.0
        f_out0 = self._out_start_fader
        f_in0 = self._in_start_fader
        eq_in0 = self._in_start_eq_low
        flt_in0 = self._in_start_filter

        if style == "bass_swap":
            # Dynamic phrase-locked bass swap centered on `sp` (e.g. Track B's first_drop_sec!)
            p_lo = max(0.22, sp - 0.04)
            p_hi = min(0.78, sp + 0.04)
            if p < p_lo:
                t = _smoothstep(p / p_lo)
                in_deck.fader = _lerp(f_in0, 1.0, t)
                out_deck.fader = f_out0
                in_deck.eq_low = eq_in0
                in_deck.eq_mid = _lerp(-0.22 - carve * 0.6, -carve * 0.35, t) if f_in0 < 0.1 else -carve * 0.25
                in_deck.eq_high = _lerp(-0.18, 0.0, t) if f_in0 < 0.1 else 0.0
                if carve > 0.05:
                    out_deck.eq_mid = _lerp(0.0, -carve * 0.55, t)
            elif p < p_hi:
                t = _smoothstep((p - p_lo) / max(0.02, p_hi - p_lo))
                in_deck.fader = 1.0
                out_deck.fader = f_out0
                in_deck.eq_low = _lerp(eq_in0, 0.0, t)
                in_deck.eq_high = 0.0
                out_deck.eq_low = _lerp(0.0, -0.98, t)
                in_deck.eq_mid = _lerp(-carve * 0.35, 0.0, t)
                if carve > 0.05:
                    out_deck.eq_mid = _lerp(-carve * 0.55, -carve, t)
            else:
                t = _smoothstep((p - p_hi) / max(0.05, 1.0 - p_hi))
                in_deck.fader = 1.0
                in_deck.eq_low = 0.0
                in_deck.eq_mid = 0.0
                in_deck.eq_high = 0.0
                out_deck.fader = _lerp(f_out0, 0.0, t)
                out_deck.eq_low = -0.98
                out_deck.eq_mid = _lerp(-carve, -max(0.55, carve), t)
                out_deck.eq_high = _lerp(0.0, -0.45, t)

        elif style == "filter_sweep":
            in_deck.fader = _lerp(f_in0, 1.0, _smoothstep(min(1.0, p / 0.65)))
            out_deck.fader = _lerp(f_out0, 0.0, _smoothstep(max(0.0, (p - 0.30) / 0.70)))
            in_deck.filter_val = _lerp(flt_in0, 0.0, _smoothstep(min(1.0, p * 1.45)))
            out_deck.filter_val = _lerp(0.0, 0.65, _smoothstep(max(0.0, (p - 0.18) / 0.82)))
            if carve > 0.05:
                out_deck.eq_mid = _lerp(0.0, -carve, _smoothstep(min(1.0, p / 0.70)))
                in_deck.eq_mid = _lerp(-carve * 0.65, 0.0, _smoothstep(max(0.0, (p - 0.20) / 0.50)))
            fx = self.mixer.fx1 if self.out_deck_id == "A" else self.mixer.fx2
            if p > 0.35:
                fx.fx_type = (
                    plan.fx_type
                    if plan is not None
                    else (item.fx_type if (item and item.fx_type in ("Hall Reverb", "Echo Delay")) else "Hall Reverb")
                )
                fx.assign_a = (self.out_deck_id == "A")
                fx.assign_b = (self.out_deck_id == "B")
                fx.enabled = True
                amt = plan.fx_amount if plan is not None else (item.fx_amount if item else 0.48)
                fx.dry_wet = _lerp(0.05, amt, (p - 0.35) / 0.65)
                self._fx_engaged = True

        elif style == "minimal_blend":
            p_lo = max(0.24, sp - 0.12)
            p_hi = min(0.76, sp + 0.12)
            if p < p_lo:
                t = _smoothstep(p / p_lo)
                in_deck.fader = _lerp(f_in0, 1.0, t)
                out_deck.fader = f_out0
                in_deck.eq_low = eq_in0
                in_deck.eq_high = _lerp(-0.32, 0.0, t) if f_in0 < 0.1 else 0.0
                if carve > 0.05:
                    in_deck.eq_mid = _lerp(-carve * 0.5, 0.0, t)
            elif p < p_hi:
                s = _smoothstep((p - p_lo) / max(0.05, p_hi - p_lo))
                in_deck.fader = 1.0
                out_deck.fader = f_out0
                in_deck.eq_low = _lerp(eq_in0, 0.0, s)
                in_deck.eq_mid = 0.0
                in_deck.eq_high = 0.0
                out_deck.eq_low = _lerp(0.0, -0.92, s)
                if carve > 0.05:
                    out_deck.eq_mid = _lerp(0.0, -carve * 0.75, s)
            else:
                s = _smoothstep((p - p_hi) / max(0.05, 1.0 - p_hi))
                in_deck.fader = 1.0
                in_deck.eq_low = 0.0
                in_deck.eq_mid = 0.0
                in_deck.eq_high = 0.0
                out_deck.fader = _lerp(f_out0, 0.0, s)
                out_deck.eq_low = -0.92
                out_deck.eq_mid = _lerp(-carve * 0.75, -max(0.40, carve), s)
                out_deck.filter_val = _lerp(0.0, 0.24, s)

        elif style == "echo_out":
            fx = self.mixer.fx1 if self.out_deck_id == "A" else self.mixer.fx2
            if p < 0.50:
                t = _smoothstep(p / 0.50)
                in_deck.fader = _lerp(f_in0, 1.0, t)
                out_deck.fader = f_out0
                in_deck.eq_low = min(eq_in0, -0.82) if f_in0 < 0.1 else eq_in0
                if carve > 0.05:
                    out_deck.eq_mid = _lerp(0.0, -carve * 0.5, t)
            else:
                fx.fx_type = "Echo Delay"
                fx.param1 = 0.45
                fx.param2 = 0.66
                fx.assign_a = (self.out_deck_id == "A")
                fx.assign_b = (self.out_deck_id == "B")
                fx.enabled = True
                self._fx_engaged = True
                s = _smoothstep((p - 0.50) / 0.50)
                amt = plan.fx_amount if plan is not None else 0.62
                fx.dry_wet = _lerp(0.22, max(0.45, amt), min(1.0, s * 1.4))
                in_deck.fader = 1.0
                out_deck.fader = _lerp(f_out0, 0.0, min(1.0, s * 1.35))
                in_deck.eq_low = _lerp(min(eq_in0, -0.82) if f_in0 < 0.1 else eq_in0, 0.0, min(1.0, s * 2.5))
                out_deck.eq_low = _lerp(0.0, -0.98, min(1.0, s * 2.5))

        elif style == "drop_cut":
            cut_p = max(0.55, min(0.85, sp if sp >= 0.55 else 0.75))
            if p < cut_p:
                s = _smoothstep(p / cut_p)
                out_deck.filter_val = _lerp(0.0, 0.52, s)
                out_deck.fader = f_out0
                in_deck.fader = _lerp(f_in0, max(f_in0, 0.45), s)
                in_deck.eq_low = eq_in0
            else:
                # Crisp ~1-beat drop slam at cut_p so Track B lands at full 0 dB impact!
                slam = _smoothstep(min(1.0, (p - cut_p) / 0.08))
                in_deck.fader = _lerp(max(f_in0, 0.45), 1.0, slam)
                in_deck.eq_low = 0.0
                out_deck.eq_low = -0.98
                out_deck.fader = _lerp(f_out0, 0.0, slam)

        if p >= 1.0:
            self._finish_transition()

    def _finish_transition(self) -> None:
        out_deck = self.mixer.get_deck(self.out_deck_id)
        in_deck = self.mixer.get_deck(self.in_deck_id)

        out_deck.pause()
        # Reset outgoing EQs/filter to flat, and LEAVE outgoing fader visibly at 0.0 so you can just slide it back up!
        self._reset_deck_controls(self.out_deck_id, fader=0.0)
        self._reset_deck_controls(self.in_deck_id, fader=1.0)

        if self._fx_engaged:
            fx = self.mixer.fx1 if self.out_deck_id == "A" else self.mixer.fx2
            fx.enabled = False
            self._fx_engaged = False

        self.active_deck_id = self.in_deck_id
        self.mixer.set_master_deck(self.in_deck_id)
        in_deck.sync_enabled = False
        self.mixer.crossfader = 0.0

        self.in_transition = False
        self.transition_progress = 0.0
        self.current_item = None
        self.active_plan = None
        self._solo_elapsed_sec = 0.0
        self._log(f"Transition complete — Deck {self.in_deck_id} is now MASTER (CH {self.out_deck_id} fader at 0%).")
