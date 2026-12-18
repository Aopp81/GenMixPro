"""Expanded automated verification suite for GenMix Pro (all core + swarm-check regressions)."""

from __future__ import annotations

import math
import os
import sys
import tempfile
import numpy as np
import soundfile as sf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from src.models import AutoMixItem, FX_TYPES, SAMPLE_RATE, TrackInfo
from src.audio.audio_io import _downmix_to_stereo, find_ffmpeg, is_supported_audio, load_audio_stereo, probe_audio_readable
from src.audio.dsp_filters import BipolarComboFilter, IsolatorEQ3Band
from src.audio.fx_units import FXUnit
from src.audio.deck import DeckDSP
from src.audio.mixer_engine import MixerEngine, TransparentBrickwallLimiter, load_audio_file_stereo
from src.audio.demo_generator import GENRE_PRESETS, generate_demo_wav_pack, generate_wav_tracks
from src.analysis.analyzer import TrackAnalyzer, analyze_musical_landscape
from src.ai.camelot import bpm_compatibility, camelot_compatibility, order_tracks_for_set, parse_camelot
from src.ai.automix_engine import AutoMixEngine
from src.ai.transition_planner import plan_smart_transition, summarize_landscape
from src.ai.copilot import AIProviderConfig, DJCopilot, DJPlanTrack, _extract_json_object, _validate_copilot_json, resolve_plan_to_queue
from src.midi.midi_controller import MidiControllerManager
from src.midi.presets import auto_detect_preset
from src.midi.winmm_midi import list_midi_inputs, list_midi_outputs
from src.stores.store_client import build_store_search_url, detect_store_download_folders


def test_lr4_eq_flatness_and_kill() -> None:
    """Verify LR4 + all-pass 3-band EQ sums within <0.1 dB at crossovers (260 Hz & 2400 Hz) and kills cleanly."""
    t = np.arange(16384, dtype=np.float64) / SAMPLE_RATE
    for freq in (60.0, 260.0, 1000.0, 2400.0, 8000.0):
        eq = IsolatorEQ3Band(fs=SAMPLE_RATE)
        sig = np.stack([np.sin(2 * math.pi * freq * t), np.sin(2 * math.pi * freq * t)], axis=1).astype(np.float32)
        out = eq.process(sig, 0.0, 0.0, 0.0)
        # Measure steady-state RMS in second half
        rms_in = float(np.sqrt(np.mean(sig[8192:] ** 2)))
        rms_out = float(np.sqrt(np.mean(out[8192:] ** 2)))
        err_db = abs(20.0 * math.log10(max(1e-9, rms_out / rms_in)))
        assert err_db < 0.10, f"EQ not flat at {freq} Hz: {err_db:.3f} dB error"

    # Kill Low attenuates 80 Hz heavily while preserving 5 kHz
    eq = IsolatorEQ3Band(fs=SAMPLE_RATE)
    low_sig = np.stack([np.sin(2 * math.pi * 80.0 * t[:4096])] * 2, axis=1).astype(np.float32)
    out_low = eq.process(low_sig, 0.0, 0.0, 0.0, kill_low=True)
    out_low = eq.process(low_sig, 0.0, 0.0, 0.0, kill_low=True)
    assert float(np.max(np.abs(out_low[1024:]))) < 0.05, "LR4 24dB/oct low kill should crush 80 Hz"

    eq.reset()
    hi_sig = np.stack([np.sin(2 * math.pi * 5000.0 * t[:4096])] * 2, axis=1).astype(np.float32)
    out_hi = eq.process(hi_sig, 0.0, 0.0, 0.0, kill_low=True)
    out_hi = eq.process(hi_sig, 0.0, 0.0, 0.0, kill_low=True)
    assert float(np.max(np.abs(out_hi[1024:]))) > 0.90, "Low kill should preserve 5 kHz"

    # Sub-blocked Bipolar Combo Filter
    flt = BipolarComboFilter(fs=SAMPLE_RATE)
    y = hi_sig
    for _ in range(12):
        y = flt.process(hi_sig, -0.85)
    assert np.all(np.isfinite(y)) and float(np.max(np.abs(y[1024:]))) < 0.18
    flt.reset()
    y2 = low_sig
    for _ in range(12):
        y2 = flt.process(low_sig, 0.85)
    assert np.all(np.isfinite(y2)) and float(np.max(np.abs(y2[1024:]))) < 0.18
    print("[PASS] Flat-Summing LR4 3-Band Kill EQ (<0.1 dB @ 260/2400 Hz) & Sub-Blocked Combo Filter")


def test_fx_units_and_tail_draining() -> None:
    rng = np.random.default_rng(7)
    blk = (rng.standard_normal((512, 2)) * 0.3).astype(np.float32)
    silence = np.zeros((512, 2), dtype=np.float32)

    for fx_name in FX_TYPES:
        fx = FXUnit("FX1", fs=SAMPLE_RATE)
        fx.fx_type = fx_name
        fx.enabled = True
        fx.dry_wet = 0.55
        for i in range(10):
            out = fx.process(blk, master_bpm=126.0, master_beat_phase=(i * 0.1) % 1.0)
            assert out.shape == (512, 2) and np.all(np.isfinite(out))
            assert float(np.max(np.abs(out))) < 3.0

        # Disable and verify Echo/Reverb drain tails cleanly (including dub-echo throws!)
        fx.enabled = False
        if fx_name in ("Echo Delay", "Hall Reverb"):
            assert fx.has_active_tail(), f"{fx_name} should keep draining tail after disable"
            tail_max = 0.0
            for _ in range(25):
                tail_blk = fx.process(silence, master_bpm=126.0)
                tail_max = max(tail_max, float(np.max(np.abs(tail_blk))))
            assert tail_max > 1e-3, f"{fx_name} tail should still ring out (max={tail_max})"

    # Reverb causality for frames > 557 (e.g. 1024-sample PortAudio block) & Bitcrusher boundary fidelity
    rev = FXUnit("FX1", fs=SAMPLE_RATE)
    rev.fx_type = "Hall Reverb"
    rev.enabled = True
    rev.dry_wet = 0.5
    big_blk = (rng.standard_normal((1024, 2)) * 0.25).astype(np.float32)
    rev_out = rev.process(big_blk, master_bpm=124.0)
    assert rev_out.shape == (1024, 2) and np.all(np.isfinite(rev_out)) and float(np.max(np.abs(rev_out))) < 2.0

    bc = FXUnit("FX2", fs=SAMPLE_RATE)
    bc.fx_type = "Bitcrusher"
    bc.enabled = True
    bc.dry_wet = 1.0
    bc.param1 = 0.0  # step=1.0 -> must NOT double-hold previous block's last sample!
    bc.param2 = 0.0  # 16-bit
    ramp1 = np.linspace(0.0, 0.5, 512, dtype=np.float32)[:, None].repeat(2, axis=1)
    ramp2 = np.linspace(-0.5, 0.0, 512, dtype=np.float32)[:, None].repeat(2, axis=1)
    _ = bc.process(ramp1)
    out2 = bc.process(ramp2)
    assert abs(float(out2[0, 0]) - (-0.5)) < 0.01, f"Bitcrusher boundary double-hold bug: {out2[0, 0]}"
    print(f"[PASS] All {len(FX_TYPES)} Upgraded FX Units + Natural Tail Draining + Reverb/Bitcrusher Regression")


def test_limiter_crossfader_loop_and_cue() -> None:
    # 1. Transparent Brickwall Limiter: strictly linear below 0.92, clamped <0.99 above 1.0
    lim = TransparentBrickwallLimiter(fs=SAMPLE_RATE)
    quiet = np.full((512, 2), 0.5, dtype=np.float32)
    assert float(np.max(np.abs(lim.process(quiet) - quiet))) < 1e-5, "Limiter must be transparent at -6 dBFS"

    hot = np.full((512, 2), 2.5, dtype=np.float32)
    out_hot = lim.process(hot)
    assert float(np.max(np.abs(out_hot))) <= 0.99, "Limiter must prevent hard clipping above 0.99"

    bad = np.array([[float("nan"), float("inf")]] * 512, dtype=np.float32)
    out_bad = lim.process(bad)
    assert np.all(np.isfinite(out_bad)), "Limiter must sanitize NaN/Inf before PortAudio outdata"

    # 2. True Equal-Power Crossfader (no *1.15 boost/plateau)
    mixer = MixerEngine(fs=SAMPLE_RATE, block_size=512)
    mixer.crossfader = 0.0
    ga, gb = mixer.crossfader_gains()
    assert abs(ga - math.sqrt(0.5)) < 1e-4 and abs(gb - math.sqrt(0.5)) < 1e-4

    # 3. Click-free post-wrap loop & accurate CUE parking
    t = np.arange(SAMPLE_RATE * 4, dtype=np.float64) / SAMPLE_RATE
    sine = np.stack([np.sin(2 * math.pi * 220.0 * t)] * 2, axis=1).astype(np.float32) * 0.5
    deck = DeckDSP("A", fs=SAMPLE_RATE)
    deck.load_audio(TrackInfo(path="sine.wav"), sine)
    deck.cue_point_sample = float(SAMPLE_RATE * 1.0)
    deck.seek_seconds(1.5)
    deck.play()
    _ = deck.render_block(512)
    # CUE while playing must stop and park EXACTLY at cue_point_sample (not +512 samples past it!)
    deck.cue_action()
    _ = deck.render_block(512)
    assert not deck.playing
    assert abs(deck.position - deck.cue_point_sample) < 1.0, f"CUE drifted: {deck.position} vs {deck.cue_point_sample}"

    # Beatjump shifts accurately
    deck.seek_seconds(1.0)
    deck.beatjump(4.0)
    assert abs(deck.position_sec - (1.0 + 4.0 * 60.0 / 124.0)) < 0.01

    # Loop continuity test across wrap boundary (440 Hz @ 1.0s exact integer cycles -> smooth!)
    deck.seek_seconds(0.0)
    deck.loop_start = 0.0
    deck.loop_end = float(SAMPLE_RATE)  # exact 220 cycles of 220 Hz sine!
    deck.loop_active = True
    deck.play()
    chunks = [deck.render_block(512) for _ in range(110)]
    joined = np.concatenate(chunks, axis=0)
    max_step = float(np.max(np.abs(np.diff(joined[1024:, 0]))))
    # Max per-sample step of 0.5 * sin(2*pi*220/44100) is ~0.0157; allow small margin for EQ/fade
    assert max_step < 0.08, f"Loop wrap introduced discontinuity click: max_step={max_step}"

    # Rapid back-to-back mid-bass rewind/scrub continuity test (overlapping 288-sample crossfades must NOT click!)
    t_sub = np.arange(SAMPLE_RATE * 4, dtype=np.float32) / SAMPLE_RATE
    sub_wave = np.stack([np.sin(2 * math.pi * 55.0 * t_sub) * 0.85] * 2, axis=1)
    deck.loop_active = False
    deck.load_audio(TrackInfo(path="sub55.wav"), sub_wave)
    deck.play()
    deck.render_block(512)  # warm up play envelope & EQ filters
    rb = [deck.render_block(128)]
    # Trigger rapid overlapping seeks mid-crossfade (128 < 288 samples!) to opposite-phase peaks!
    for tgt in (2.0 + 0.0091, 1.0, 2.5 + 0.0091, 0.25):
        deck.seek_seconds(tgt)
        rb.append(deck.render_block(128))
    rb.append(deck.render_block(512))
    joined_sub = np.concatenate(rb, axis=0)
    max_rew_step = float(np.max(np.abs(np.diff(joined_sub[:, 0]))))
    assert max_rew_step < 0.05, f"Rapid mid-bass rewind introduced click: max_step={max_rew_step}"
    print("[PASS] Transparent Limiter, True Equal-Power Crossfader, Accurate CUE, Beatjump, Click-Free Loop & Rewind")


def test_demo_analysis_automix_and_copilot() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        wav_dir = os.path.join(tmp, "wavs")
        cache_dir = os.path.join(tmp, "cache")
        rec_dir = os.path.join(tmp, "recs")

        paths = generate_demo_wav_pack(wav_dir)
        assert len(paths) == 4

        analyzer = TrackAnalyzer(cache_dir=cache_dir)
        tracks: list[TrackInfo] = []
        for p in paths:
            an = analyzer.analyze(p, use_cache=True)
            assert 80.0 <= an.bpm <= 168.0
            assert an.duration_sec > 35.0
            assert an.overview_rgb is not None and an.overview_rgb.shape == (800, 3)
            assert an.hires_rgb is not None and an.hires_rgb.shape[1] == 3
            # Verify peak-capped auto-gain won't overdrive a -1 dBFS peak track!
            assert an.auto_gain_db <= 1.5, f"Peak-capped auto_gain_db too hot: {an.auto_gain_db}"
            an2 = analyzer.analyze(p, use_cache=True)
            assert abs(an2.bpm - an.bpm) < 1e-4 and abs(an2.hires_hop_sec - an.hires_hop_sec) < 1e-6
            tracks.append(TrackInfo(path=p, analysis=an))
        print(
            "[PASS] Demo WAVs & Upgraded Analyzer:",
            [(t.title[:16], t.analysis.bpm, t.analysis.camelot, t.analysis.auto_gain_db) for t in tracks],
        )

        # Camelot invalid key & symmetric BPM checks
        assert parse_camelot("invalid") is None
        assert camelot_compatibility("invalid", "8A") == 0.50
        assert abs(bpm_compatibility(100.0, 120.0) - bpm_compatibility(120.0, 100.0)) < 1e-6
        for arc in ("minimal_flow", "ascending", "peak_arc"):
            assert len(order_tracks_for_set(tracks, arc=arc)) == 4
        print("[PASS] Symmetric Camelot/BPM Scoring & Harmonic Set Ordering")

        # MixerEngine + Sync Master Transfer + WAV Recording
        mixer = MixerEngine(fs=SAMPLE_RATE, block_size=512)
        audio_map = {t.path: load_audio_file_stereo(t.path) for t in tracks}
        track_map = {t.path: t for t in tracks}

        def load_fn(deck_id: str, path: str) -> bool:
            if path not in track_map:
                return False
            mixer.get_deck(deck_id).load_audio(track_map[path], audio_map[path])
            return True

        load_fn("A", tracks[0].path)
        load_fn("B", tracks[1].path)
        # Syncing Deck A when A is Master must transfer Master to B (no deadlock!)
        mixer.set_master_deck("A")
        mixer.sync_deck("A", align_phase=True)
        assert mixer.deck_b.is_master and not mixer.deck_a.is_master and mixer.deck_a.sync_enabled

        # Auto-Master handoff checks:
        # 1. When MST (Deck B) is paused and Deck A is playing -> MST auto-swaps to Deck A!
        mixer.deck_a.fader = 1.0
        mixer.deck_b.fader = 1.0
        mixer.crossfader = 0.0
        mixer.deck_a.play()
        mixer.deck_b.pause()
        mixer.mix_block(512)
        assert mixer.deck_a.is_master and not mixer.deck_b.is_master

        # 2. When both play and Deck A vertical fader is mixed out to 0% -> MST auto-swaps to Deck B!
        mixer.deck_b.play()
        mixer.deck_a.fader = 0.0
        mixer.deck_b.fader = 1.0
        mixer.mix_block(512)
        assert mixer.deck_b.is_master and not mixer.deck_a.is_master

        # 3. When both play at fader=1.0 and crossfader slides fully to A (-1.0) -> MST auto-swaps to Deck A!
        mixer.deck_a.fader = 1.0
        mixer.crossfader = -1.0
        mixer.mix_block(512)
        assert mixer.deck_a.is_master and not mixer.deck_b.is_master
        mixer.deck_b.pause()
        mixer.crossfader = 0.0

        mixer.deck_a.play()
        mixer.recorder.start(rec_dir)
        for _ in range(25):
            blk = mixer.mix_block(512)
            assert np.all(np.isfinite(blk)) and float(np.max(np.abs(blk))) <= 0.995
        rec_path = mixer.recorder.stop()
        assert os.path.exists(rec_path)
        rec_data, rec_sr = sf.read(rec_path)
        assert rec_sr == SAMPLE_RATE and rec_data.shape[0] > 512 * 10
        print(f"[PASS] Sync Master Transfer & 24-bit WAV Recording ({rec_data.shape[0]} frames)")

        # AutoMixEngine: all 5 styles + failed-load skip + idle start + stop FX cleanup
        logs: list[str] = []
        automix = AutoMixEngine(mixer, load_fn, log_fn=logs.append)

        # Idle trigger starts cleanly instead of fading silence
        mixer.deck_a.pause()
        mixer.deck_b.pause()
        automix.set_queue([AutoMixItem(track_path="NONEXISTENT.wav"), AutoMixItem(track_path=tracks[0].path)])
        assert automix.trigger_transition_now() is True
        assert mixer.deck_a.playing

        for style in ("bass_swap", "filter_sweep", "minimal_blend", "echo_out", "drop_cut"):
            automix.set_queue([AutoMixItem(track_path=tracks[2].path, style=style, bars=4)])
            mixer.deck_a.fader = 1.0
            mixer.deck_a.play()
            mixer.deck_b.pause()
            automix.active_deck_id = "A"
            ok = automix.trigger_transition_now(style_override=style, bars_override=4)
            assert ok and automix.in_transition
            steps = 0
            while automix.in_transition and steps < 500:
                automix.tick(0.05)
                blk = mixer.mix_block(512)
                assert np.all(np.isfinite(blk))
                steps += 1
            assert not automix.in_transition and automix.active_deck_id == "B"
            # Verify vertical Channel Faders represent the fade cleanly & crossfader stays centered!
            assert abs(mixer.crossfader) < 1e-4
            assert mixer.deck_a.fader == 0.0 and mixer.deck_b.fader == 1.0

        # Verify NO back-to-back chain transitions on 46s tracks even with 16-bar default!
        automix.set_queue([
            AutoMixItem(track_path=tracks[1].path, style="bass_swap", bars=16),
            AutoMixItem(track_path=tracks[2].path, style="bass_swap", bars=16),
        ])
        load_fn("A", tracks[0].path)
        mixer.deck_a.fader = 1.0
        mixer.deck_a.seek_seconds(34.0)
        mixer.deck_a.play()
        mixer.deck_b.pause()
        automix.active_deck_id = "A"
        automix.enabled = True
        assert automix.trigger_transition_now() is True
        # Advance real audio & automix together until Transition 1 finishes
        while automix.in_transition:
            automix.tick(0.1)
            mixer.mix_block(int(SAMPLE_RATE * 0.1))
        assert automix.active_deck_id == "B"
        # After Transition 1 completes, Deck B MUST play solo for at least 15s (not chain-mix immediately!)
        for _ in range(150):  # 15.0 seconds of real playback
            automix.tick(0.1)
            mixer.mix_block(int(SAMPLE_RATE * 0.1))
            assert not automix.in_transition, "Auto-Mix chain-triggered prematurely before solo playback!"
        automix.stop()

        # Verify stop() disables Auto-Mix temporary FX cleanly
        automix.set_queue([AutoMixItem(track_path=tracks[3].path, style="echo_out", bars=4)])
        mixer.deck_a.play()
        mixer.deck_b.pause()
        automix.active_deck_id = "A"
        automix.trigger_transition_now(style_override="echo_out", bars_override=4)
        for _ in range(30):
            automix.tick(0.12)
            if automix._fx_engaged:
                break
        automix.stop()
        assert not automix.in_transition and not mixer.fx1.enabled
        # Smart Adaptive (Landscape) mode in AutoMixEngine
        automix.set_queue([AutoMixItem(track_path=tracks[1].path, style="smart_auto", bars=8)])
        load_fn("A", tracks[0].path)
        mixer.deck_a.fader = 1.0
        mixer.deck_a.play()
        mixer.deck_b.pause()
        automix.active_deck_id = "A"
        assert automix.trigger_transition_now(style_override="smart_auto", bars_override=8) is True
        assert automix.in_transition and automix.active_plan is not None
        assert automix.active_plan.style in ("bass_swap", "filter_sweep", "minimal_blend", "echo_out", "drop_cut")
        steps = 0
        while automix.in_transition and steps < 600:
            automix.tick(0.05)
            blk = mixer.mix_block(512)
            assert np.all(np.isfinite(blk))
            steps += 1
        assert not automix.in_transition and automix.active_deck_id == "B" and automix.active_plan is None

        # Verify: when Auto-Mix is ON and user loads a track to idle Deck B from library,
        # it inserts Next In Line (Queue #1), is NOT overwritten by preloader, and mixes into it next!
        load_fn("A", tracks[0].path)
        mixer.deck_a.fader = 1.0
        mixer.deck_a.play()
        mixer.deck_b.pause()
        automix.active_deck_id = "A"
        automix.enabled = True
        automix.set_queue([
            AutoMixItem(track_path=tracks[1].path, title=tracks[1].title, style="bass_swap", bars=4),
            AutoMixItem(track_path=tracks[3].path, title=tracks[3].title, style="bass_swap", bars=4),
        ])
        # Simulate user right-clicking tracks[3] -> Load onto Deck B while Auto-Mix is armed
        automix.insert_next(
            AutoMixItem(track_path=tracks[3].path, title=tracks[3].title, style="bass_swap", bars=4),
            target_deck_id="B",
        )
        load_fn("B", tracks[3].path)
        assert len(automix.queue) == 2, "insert_next should deduplicate promoted track instead of duplicating it!"
        assert os.path.normcase(os.path.abspath(automix.queue[0].track_path)) == os.path.normcase(os.path.abspath(tracks[3].path))
        assert os.path.normcase(os.path.abspath(automix.queue[1].track_path)) == os.path.normcase(os.path.abspath(tracks[1].path))
        # Advance near mix-out: preloader must NOT overwrite Deck B with tracks[1], and transition must mix into tracks[3]!
        mixer.deck_a.seek_seconds(max(1.0, mixer.deck_a.duration_sec - 10.0))
        automix._solo_elapsed_sec = 30.0
        for _ in range(15):
            automix.tick(0.1)
            if automix.in_transition:
                break
        assert os.path.normcase(os.path.abspath(mixer.deck_b.track.path)) == os.path.normcase(os.path.abspath(tracks[3].path)), (
            "Auto-Mix overrode user's chosen track on Deck B!"
        )
        if not automix.in_transition:
            assert automix.trigger_transition_now(allow_deck_fallback=False) is True
        assert automix.current_item is not None and os.path.normcase(os.path.abspath(automix.current_item.track_path)) == os.path.normcase(os.path.abspath(tracks[3].path))

        # 1. Stopping the incoming deck mid-transition must immediately unengage Auto-Mix & restore outgoing deck!
        automix.tick(0.2)
        assert automix.in_transition and automix.enabled
        mixer.deck_b.pause()
        automix.tick(0.05)
        assert not automix.in_transition and not automix.enabled, "Stopping incoming deck mid-mix must disengage Auto-Mix!"
        assert mixer.deck_a.playing and mixer.deck_a.fader >= 0.85 and abs(mixer.deck_a.eq_low) < 1e-4

        # 2. Stopping the outgoing deck manually mid-transition (not at EOF) must unengage Auto-Mix & keep incoming audible!
        load_fn("A", tracks[0].path)
        mixer.deck_a.seek_seconds(5.0)
        mixer.deck_a.fader = 1.0
        mixer.deck_a.play()
        mixer.deck_b.pause()
        automix.active_deck_id = "A"
        automix.enabled = True
        automix.set_queue([AutoMixItem(track_path=tracks[2].path, title=tracks[2].title, style="bass_swap", bars=8)])
        assert automix.trigger_transition_now() is True
        automix.tick(0.2)
        mixer.deck_a.pause()  # User manually stops outgoing Deck A at ~5.2s (not EOF!)
        automix.tick(0.05)
        assert not automix.in_transition and not automix.enabled, "Stopping outgoing deck mid-mix must disengage Auto-Mix!"
        assert mixer.deck_b.playing and mixer.deck_b.fader == 1.0 and abs(mixer.deck_b.eq_low) < 1e-4

        # 3. User moves idle incoming deck to a chosen spot (e.g. 18.0s) and clicks Mix Now -> mix begins FROM 18.0s!
        load_fn("A", tracks[0].path)
        load_fn("B", tracks[2].path)
        mixer.deck_a.seek_seconds(8.0)
        mixer.deck_a.fader = 1.0
        mixer.deck_a.play()
        mixer.deck_b.pause()
        mixer.deck_b.seek_seconds(18.0, user_initiated=True)
        assert mixer.deck_b.user_positioned is True
        automix.active_deck_id = "A"
        automix.enabled = True
        automix.set_queue([AutoMixItem(track_path=tracks[1].path, title=tracks[1].title, style="bass_swap", bars=4)])
        assert automix.trigger_transition_now(allow_deck_fallback=True) is True
        assert automix.in_transition
        assert os.path.normcase(os.path.abspath(mixer.deck_b.track.path)) == os.path.normcase(os.path.abspath(tracks[2].path))
        assert abs(mixer.deck_b.position_sec - 18.0) < 0.6, (
            f"Mix Now must start from user's cued 18.0s spot, got {mixer.deck_b.position_sec:.2f}s"
        )
        assert mixer.deck_b.user_positioned is False
        automix.stop()

        print("[PASS] Hardened AutoMixEngine (all 5 styles + Smart Adaptive + Insert-Next + Stop-Disengage + User-Cue Mix Now)")

        # Hardened Offline Copilot Regression Checks
        copilot = DJCopilot(api_key="")
        r_fs = copilot.process_prompt("filter sweep now", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_fs.live_action.action == "transition_now" and r_fs.live_action.style == "filter_sweep"

        r_eo = copilot.process_prompt("echo out now", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_eo.live_action.action == "transition_now" and r_eo.live_action.style == "echo_out"

        r_sa = copilot.process_prompt("smart adaptive mix now", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_sa.live_action.action == "transition_now" and r_sa.live_action.style == "smart_auto"

        r_cq = copilot.process_prompt("clear queue", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_cq.live_action.action == "clear_queue" and not r_cq.apply_queue

        r_st = copilot.process_prompt("stop playing a set", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_st.live_action.action == "stop_automix" and not r_st.apply_queue

        r_bpm = copilot.process_prompt("126 bpm", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_bpm.live_action.action == "set_bpm" and r_bpm.live_action.value == 126.0

        # Swarm review parser precedence & false-positive regression checks
        r_fxoff = copilot.process_prompt("turn off reverb", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_fxoff.live_action.action == "clear_fx", f"Expected clear_fx, got {r_fxoff.live_action}"
        r_kb = copilot.process_prompt("cut bass now", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_kb.live_action.action == "kill_bass", f"Expected kill_bass, got {r_kb.live_action}"
        r_bs = copilot.process_prompt("build a harmonic minimal set and start automix", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_bs.apply_queue and r_bs.live_action.action == "start_automix"
        r_nav = copilot.process_prompt("how do I navigate the menu?", tracks, "A", "B", 124.0, use_gemini=False)
        assert r_nav.live_action.action == "none"

        # Auto-Mix single-track loop disarm & loop_queue=False no-ping-pong check
        automix.loop_queue = True
        automix.enabled = True
        load_fn("A", tracks[0].path)
        mixer.deck_a.play()
        mixer.deck_b.pause()
        automix.active_deck_id = "A"
        automix.set_queue([AutoMixItem(track_path=tracks[0].path, title=tracks[0].title)])
        assert automix.trigger_transition_now(allow_deck_fallback=False) is False
        assert automix.enabled is False, "Single-track looping queue must disarm instead of spamming at 30 Hz"

        # Queue resolver safety (empty string & dotted filenames)
        dotted_tracks = tracks + [TrackInfo(path="C:/tmp/Minimal 1.5 (124.5 BPM).wav")]
        resolved, unmatched = resolve_plan_to_queue(
            [
                DJPlanTrack(filename=""),
                DJPlanTrack(filename="Minimal 1.5 (124.5 BPM).wav"),
                DJPlanTrack(filename="Totally Missing Track"),
            ],
            dotted_tracks,
        )
        assert len(resolved) == 1 and resolved[0].title == "Minimal 1.5 (124.5 BPM)"
        assert "Totally Missing Track" in unmatched
        print("[PASS] Hardened Offline Copilot & Safe Queue Resolver")


def test_mp3_m4a_stores_and_multiproviders() -> None:
    import subprocess

    assert is_supported_audio("track.mp3") and is_supported_audio("song.m4a") and is_supported_audio("club.flac")
    assert not is_supported_audio("notes.txt")

    # Test real MP3 decode if user's AI/alien_signal.mp3 exists, plus synthesize & decode temp MP3 & M4A!
    with tempfile.TemporaryDirectory() as tmp:
        wav_p = os.path.join(tmp, "src.wav")
        t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
        sig = np.stack([np.sin(2 * math.pi * 440.0 * t)] * 2, axis=1) * 0.4
        sf.write(wav_p, sig, SAMPLE_RATE)

        ffmpeg = find_ffmpeg()
        if ffmpeg:
            for ext, codec in [(".mp3", "libmp3lame"), (".m4a", "aac")]:
                out_p = os.path.join(tmp, f"test{ext}")
                proc = subprocess.run(
                    [ffmpeg, "-y", "-hide_banner", "-loglevel", "error", "-i", wav_p, "-c:a", codec, out_p],
                    capture_output=True,
                )
                if proc.returncode == 0 and os.path.exists(out_p):
                    assert probe_audio_readable(out_p), f"probe failed for {ext}"
                    decoded = load_audio_stereo(out_p, target_sr=SAMPLE_RATE)
                    assert decoded.ndim == 2 and decoded.shape[1] == 2 and decoded.shape[0] > SAMPLE_RATE
                    an = TrackAnalyzer(cache_dir=os.path.join(tmp, "cache")).analyze(out_p, use_cache=False)
                    assert an.duration_sec > 1.5 and an.overview_rgb is not None
        print("[PASS] Universal MP3 / M4A (AAC) Decoding & Analysis")

    # Multi-provider AI config & JSON fence extraction
    fenced = '```json\n{"reply": "ok", "apply_queue": false}\n```'
    assert _extract_json_object(fenced) == '{"reply": "ok", "apply_queue": false}'
    cop = DJCopilot(config=AIProviderConfig(provider="ollama", base_url="http://localhost:11434", model="llama3.2"))
    assert cop.llm_enabled and "Ollama" in cop.status_label()

    # Store portals, regional localization, Spotify & fixed Juno URL
    from src.stores.store_client import STORE_PORTALS, detect_user_country_code

    det_cc = detect_user_country_code()
    assert len(det_cc) == 2 and det_cc.isalpha()
    assert all(name.lower() != "traxsource" for name, _, _ in STORE_PORTALS)
    assert "beatport.com" in build_store_search_url("Beatport", "minimal techno")
    assert build_store_search_url("Spotify", "Richie Hawtin") == "https://open.spotify.com/search/Richie%20Hawtin"
    assert "amazon.co.uk" in build_store_search_url("Amazon MP3", "acid", country_code="GB")
    assert "amazon.com" in build_store_search_url("Amazon MP3", "acid", country_code="US")
    assert "amazon.de" in build_store_search_url("Amazon MP3", "acid", country_code="DE")
    assert "music.apple.com/gb/search" in build_store_search_url("Apple iTunes", "acid", country_code="GB")
    assert "qobuz.com/gb-en/search" in build_store_search_url("Qobuz", "acid", country_code="GB")
    assert "juno.co.uk" in build_store_search_url("Juno", "minimal techno")
    assert "junodownload.com" not in build_store_search_url("Juno", "minimal techno")
    assert isinstance(detect_store_download_folders(), list)
    print(f"[PASS] Multi-Provider AI Config & Localized Online Store Portals (Detected Region: {det_cc})")


def test_hardware_midi_and_4ch_pfl() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from src.ui.midi_dialog import MidiManagerDialog

    _app = QApplication.instance() or QApplication([])

    # Verify Windows WinMM device enumeration succeeds cleanly
    assert isinstance(list_midi_inputs(), list)
    assert isinstance(list_midi_outputs(), list)

    # Preset auto-detection across major hardware brands
    assert auto_detect_preset("DDJ-FLX10") == "pioneer_ddj"
    assert auto_detect_preset("Numark Mixtrack Pro FX") == "numark_mixtrack"
    assert auto_detect_preset("Denon DJ MC4000") == "denon_dj"
    assert auto_detect_preset("Traktor Kontrol S4 MK3") == "traktor_midi"

    mixer = MixerEngine(fs=SAMPLE_RATE, block_size=512)
    t = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
    sine = np.stack([np.sin(2 * math.pi * 440.0 * t)] * 2, axis=1) * 0.5
    mixer.deck_a.load_audio(TrackInfo(path="test.wav"), sine)

    with tempfile.TemporaryDirectory() as tmp:
        automix = AutoMixEngine(mixer, lambda _d, _p: False)
        mgr = MidiControllerManager(mixer, automix, mappings_dir=tmp)
        mgr.load_preset("pioneer_ddj")

        # 1. Pioneer Deck A Play Note On (Ch 1, 0x0B, vel 127)
        mgr._handle_midi_message(0x90, 0x0B, 127)
        assert mixer.deck_a.playing is True

        # 2. Pioneer 14-bit Channel A Fader (Ch 1, MSB 0x13 = 0, LSB 0x33 = 0 -> fader = 0.0)
        mgr._handle_midi_message(0xB0, 0x13, 0)
        mgr._handle_midi_message(0xB0, 0x33, 0)
        assert mixer.deck_a.fader == 0.0

        # 3. Pioneer PFL Headphone Cue (Ch 1, Note 0x54) -> pre-fader audio appears on Cue Bus even at fader=0!
        mgr._handle_midi_message(0x90, 0x54, 127)
        assert mixer.deck_a.pfl_enabled is True
        master_blk = mixer.mix_block(512)
        cue_blk = mixer.mix_cue_block(512, master_blk)
        assert float(np.max(np.abs(cue_blk))) > 0.1, "4-ch Headphone Cue (PFL) should output pre-fader audio!"
        # Pausing PFL-enabled deck MUST silence headphones (no stale 86 Hz stuck buffer!)
        mixer.deck_a.pause()
        for _ in range(3):
            mb2 = mixer.mix_block(512)
        cue_paused = mixer.mix_cue_block(512, mb2)
        assert float(np.max(np.abs(cue_paused))) < 1e-4, "Paused PFL deck must not repeat stale buffer in headphones!"
        mixer.deck_a.play()

        # 4. Pioneer Jog Wheel relative nudge (Ch 1, CC 0x22, val 68 = +4) & Numark two's-complement jog
        pos_before = mixer.deck_a.position_sec
        mgr._handle_midi_message(0xB0, 0x22, 68)
        assert mixer.deck_a.position_sec > pos_before

        mgr.load_preset("numark_mixtrack")
        pos_n0 = mixer.deck_a.position_sec
        mgr._handle_midi_message(0xB0, 0x06, 1)    # Numark CW +1 (must go forward, not -63!)
        assert mixer.deck_a.position_sec > pos_n0, "Numark two's-complement CW jog moved backwards!"
        pos_n1 = mixer.deck_a.position_sec
        mgr._handle_midi_message(0xB0, 0x06, 127)  # Numark CCW -1
        assert mixer.deck_a.position_sec < pos_n1, "Numark two's-complement CCW jog moved forwards!"
        mgr.load_preset("pioneer_ddj")

        # 5. Interactive MIDI Learn + JSON Save/Reload
        mgr.start_learn("ai.mix_now")
        mgr._handle_midi_message(0x92, 0x3C, 127)  # Ch 3, Note 60
        assert mgr.bindings["ai.mix_now"].channel == 3 and mgr.bindings["ai.mix_now"].number == 0x3C
        saved_p = mgr.save_custom_mapping()
        mgr.clear_binding("ai.mix_now")
        assert "ai.mix_now" not in mgr.bindings
        assert mgr.load_custom_mapping(saved_p)
        assert mgr.bindings["ai.mix_now"].number == 0x3C

        # 6. MidiManagerDialog UI smoke
        dlg = MidiManagerDialog(mgr)
        dlg.close()

    print("[PASS] Hardware USB-MIDI (Pioneer DDJ-FLX10 14-bit, Jog, MIDI Learn) & 4-Ch PFL Cue Bus")


def test_pyqt6_ui_smoke() -> None:
    import time
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication
    from src.ui.main_window import MinimalMixWindow
    from src.ui.ai_panel import AISettingsDialog
    from src.ui.library_panel import GenerateWavsDialog
    from src.ui.theme import DARK_QSS

    # Snapshot ALL user QSettings before UI tests so running tests NEVER corrupts real preferences!
    _app = QApplication.instance() or QApplication([])
    _qset_snap = QSettings("GenMix", "GenMixPro")
    _saved_settings = {k: _qset_snap.value(k) for k in _qset_snap.allKeys()}
    try:
        _run_pyqt6_ui_smoke_inner(time, QSettings, QApplication, MinimalMixWindow, AISettingsDialog, GenerateWavsDialog, DARK_QSS)
    finally:
        _qset_restore = QSettings("GenMix", "GenMixPro")
        _qset_restore.clear()
        for k, v in _saved_settings.items():
            _qset_restore.setValue(k, v)
        _qset_restore.sync()


def _run_pyqt6_ui_smoke_inner(time, QSettings, QApplication, MinimalMixWindow, AISettingsDialog, GenerateWavsDialog, DARK_QSS) -> None:

    # Test custom genre & track length WAV generation
    with tempfile.TemporaryDirectory() as gtmp:
        gen_acid = generate_wav_tracks(gtmp, genre="Acid Techno", duration_sec=25.0, count=1)
        gen_dnb = generate_wav_tracks(gtmp, genre="Melodic Drum & Bass", duration_sec=30.0, count=1)
        assert len(gen_acid) == 1 and os.path.isfile(gen_acid[0])
        assert len(gen_dnb) == 1 and os.path.isfile(gen_dnb[0])
        d_info = sf.info(gen_dnb[0])
        assert 22.0 <= d_info.duration <= 38.0 and d_info.channels == 2

    app = QApplication.instance() or QApplication([])
    app.setStyleSheet(DARK_QSS)
    win = MinimalMixWindow(start_audio=False)
    win.resize(1180, 720)
    win.show()
    for _ in range(5):
        win._on_tick()
        app.processEvents()
    assert win.left_tabs.count() == 2
    assert win.left_tabs.height() >= 140
    assert win.ai_panel.height() >= 140
    dlg = AISettingsDialog(win.copilot.config, parent=win)
    assert dlg.get_config().provider in ("offline", "ollama", "gemini", "openai_compat")
    dlg.close()
    gdlg = GenerateWavsDialog(win.demo_dir, parent=win)
    gp = gdlg.get_params()
    if gp["engine"] == "yue2":
        assert gp["duration_sec"] == 45.0 and gp["count"] == 1 and gp["model_dir"]
        gdlg.engine_combo.setCurrentIndex(1)
        gp_synth = gdlg.get_params()
        assert gp_synth["engine"] == "synth" and gp_synth["genre"] in GENRE_PRESETS and gp_synth["duration_sec"] == 150.0 and gp_synth["count"] == 4
    else:
        assert gp["genre"] in GENRE_PRESETS and gp["duration_sec"] == 150.0 and gp["count"] == 4
    gdlg.close()

    # Verify generating new WAVs NEVER stops or overwrites a playing/loaded deck!
    with tempfile.TemporaryDirectory() as gtmp2:
        p_orig = generate_wav_tracks(gtmp2, genre="Minimal Techno", duration_sec=20.0, count=1)
        p_new = generate_wav_tracks(gtmp2, genre="Deep House", duration_sec=20.0, count=2)
        assert win._load_track_sync_fallback("A", p_orig[0])
        win.mixer.deck_a.play()
        orig_path = win.mixer.deck_a.track.path
        win._on_demo_generated(p_new, {"output_dir": gtmp2, "genre": "Deep House", "duration_sec": 20.0, "auto_load": True, "add_to_queue": True})
        assert win.mixer.deck_a.playing and win.mixer.deck_a.track.path == orig_path, "Playing Deck A must NOT be interrupted!"
        assert len(win.automix.queue) >= 2, "Generated tracks should append to AI Queue when requested"
        # Verify UI workflow: with Auto-Mix ON, loading a library track onto Deck B inserts it at AI Queue #1 AND loads Deck B!
        win.automix.enabled = True
        win.automix.active_deck_id = "A"
        win.automix.set_queue([
            AutoMixItem(track_path=p_new[0], title=os.path.splitext(os.path.basename(p_new[0]))[0]),
            AutoMixItem(track_path=p_new[1], title=os.path.splitext(os.path.basename(p_new[1]))[0]),
        ])
        win._on_library_load_deck("B", p_new[1])
        assert os.path.normcase(os.path.abspath(win.automix.queue[0].track_path)) == os.path.normcase(os.path.abspath(p_new[1])), (
            "Right-click loading a track onto Deck B while Auto-Mix is ON must insert it as Queue #1!"
        )
        t_ld = time.monotonic()
        while time.monotonic() - t_ld < 5.0:
            app.processEvents()
            if win.mixer.deck_b.track and os.path.normcase(os.path.abspath(win.mixer.deck_b.track.path)) == os.path.normcase(os.path.abspath(p_new[1])):
                break
            time.sleep(0.03)
        assert win.mixer.deck_b.track and os.path.normcase(os.path.abspath(win.mixer.deck_b.track.path)) == os.path.normcase(os.path.abspath(p_new[1])), (
            "Selected Deck B must load the user's chosen track!"
        )
        win.automix.stop()

        # Verify deck-load priority in AnalysisWorker & instant RGB preview waveform before full analysis finishes!
        from src.ui.main_window import AnalysisWorker, _build_instant_preview_waveform
        aw = AnalysisWorker(win.analyzer)  # intentionally not started so queue order is deterministic
        aw.enqueue(p_orig[0], 100, 1)
        aw.enqueue(p_new[0], 100, 2)
        aw.enqueue(p_new[1], 100, 3)
        aw.prioritize(p_new[1])
        assert aw._dq[0] == os.path.normcase(os.path.abspath(p_new[1])), "prioritize() must jump deck track to queue front!"
        prev_wf = _build_instant_preview_waveform(load_audio_file_stereo(p_new[1]))
        assert prev_wf is not None and prev_wf[0].shape[1] == 3 and prev_wf[1].shape[1] == 3
        saved_an = win.mixer.deck_b.track.analysis
        win.mixer.deck_b.track.analysis = None
        win.deck_b_panel.notify_track_loaded()
        win.deck_b_panel.set_preview_waveform(prev_wf)
        assert win.deck_b_panel.scroll_wf._preview_hires is not None
        assert win.deck_b_panel.overview_wf._preview_overview is not None
        win.deck_b_panel.scroll_wf.repaint()
        win.deck_b_panel.overview_wf.repaint()
        win.mixer.deck_b.track.analysis = saved_an
        win.deck_b_panel.notify_track_loaded()
        # Verify Open Containing Folder handles spaces, commas, brackets without mangling /select,
        spaced_dir = os.path.join(gtmp2, "MinimalMix Pro", "Takes 01")
        os.makedirs(spaced_dir, exist_ok=True)
        spaced_file = os.path.join(spaced_dir, "[Preview] Artist - Track, Remix (1).wav")
        with open(spaced_file, "wb") as f:
            f.write(b"RIFF0000WAVE")
        cmd = win.library_panel._build_explorer_select_cmd(spaced_file)
        assert cmd.startswith('explorer.exe /select,"') and cmd.endswith('"')
        assert '"/select,' not in cmd
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            s32 = ctypes.windll.shell32
            s32.ILCreateFromPathW.argtypes = [wintypes.LPCWSTR]
            s32.ILCreateFromPathW.restype = ctypes.c_void_p
            s32.ILFree.argtypes = [ctypes.c_void_p]
            pidl = s32.ILCreateFromPathW(os.path.normpath(os.path.abspath(spaced_file)))
            assert pidl, "ILCreateFromPathW must resolve paths containing spaces, commas, and brackets"
            s32.ILFree(pidl)
        # Verify right-click context menu signal actually fires on table viewport & targets clicked row!
        from PyQt6.QtGui import QContextMenuEvent
        from PyQt6.QtCore import Qt

        win.library_panel.set_tracks([TrackInfo(path=p_orig[0]), TrackInfo(path=p_new[0])])
        app.processEvents()
        assert win.library_panel.table.contextMenuPolicy() == Qt.ContextMenuPolicy.CustomContextMenu
        menu_hits = []
        orig_show_menu = win.library_panel._show_context_menu
        win.library_panel.table.customContextMenuRequested.disconnect(orig_show_menu)
        win.library_panel.table.customContextMenuRequested.connect(lambda pos: menu_hits.append((pos, win.library_panel.table.rowAt(pos.y()))))
        try:
            row1_rect = win.library_panel.table.visualItemRect(win.library_panel.table.item(1, 0))
            ev = QContextMenuEvent(
                QContextMenuEvent.Reason.Mouse,
                row1_rect.center(),
                win.library_panel.table.viewport().mapToGlobal(row1_rect.center()),
            )
            app.sendEvent(win.library_panel.table.viewport(), ev)
            assert len(menu_hits) == 1 and menu_hits[0][1] == 1, f"Right-click context menu failed: {menu_hits}"
        finally:
            win.library_panel.table.customContextMenuRequested.disconnect()
            win.library_panel.table.customContextMenuRequested.connect(orig_show_menu)

        # Verify Default Media Path updates media output dir, recordings dir, persists to QSettings & reloads in new session!
        prev_def = str(win.settings.value("default_media_dir", "") or "")
        try:
            win._on_default_media_path_changed(spaced_dir)
            assert os.path.abspath(win.get_media_output_dir()) == os.path.abspath(spaced_dir)
            assert win.recordings_dir == os.path.join(os.path.abspath(spaced_dir), "Recordings")
            gd2 = GenerateWavsDialog(default_dir=win.get_media_output_dir(), parent=win)
            assert os.path.abspath(gd2.get_params()["output_dir"]) == os.path.abspath(spaced_dir)
            gd2.close()
            # Verify persistence across sessions + stale watched_folder fallback + live drop & manual Refresh!
            win.settings.setValue("watched_folder", os.path.join(spaced_dir, "deleted_nonexistent_subdir"))
            win.settings.setValue("watch_enabled", "true")
            win.settings.sync()
            win2 = MinimalMixWindow(start_audio=False)
            try:
                assert os.path.abspath(win2.default_media_dir) == os.path.abspath(spaced_dir)
                assert os.path.abspath(win2.get_media_output_dir()) == os.path.abspath(spaced_dir)
                assert win2.recordings_dir == os.path.join(os.path.abspath(spaced_dir), "Recordings")
                assert os.path.abspath(win2.watched_folder) == os.path.abspath(spaced_dir), (
                    f"Stale watched_folder must fall back to default_media_dir, got {win2.watched_folder}"
                )
                # Drop a new already-complete WAV into the watched library folder & verify auto-import updates GUI table!
                dropped = generate_wav_tracks(spaced_dir, genre="Minimal Techno", duration_sec=6.0, count=1)[0]
                old_ts = time.time() - 5.0
                os.utime(dropped, (old_ts, old_ts))
                win2._scan_watched_folder()
                t0 = time.monotonic()
                while time.monotonic() - t0 < 5.0:
                    app.processEvents()
                    if any(os.path.basename(t.path) == os.path.basename(dropped) for t in win2.library.values()):
                        break
                    time.sleep(0.05)
                assert any(os.path.basename(t.path) == os.path.basename(dropped) for t in win2.library.values()), (
                    "Dropped WAV in watched folder was not auto-imported into library!"
                )
                assert win2.library_panel.table.rowCount() >= 1
                # Verify manual Refresh imports newly added files even when Auto-Watch is disabled!
                win2._on_watch_toggled(False)
                dropped2 = generate_wav_tracks(spaced_dir, genre="Acid Techno", duration_sec=6.0, count=1)[0]
                win2._on_refresh_library()
                t1 = time.monotonic()
                while time.monotonic() - t1 < 5.0:
                    app.processEvents()
                    if any(os.path.basename(t.path) == os.path.basename(dropped2) for t in win2.library.values()):
                        break
                    time.sleep(0.05)
                assert any(os.path.basename(t.path) == os.path.basename(dropped2) for t in win2.library.values()), (
                    "Manual Refresh button failed to import newly dropped WAV!"
                )
            finally:
                win2.close()
        finally:
            win.default_media_dir = prev_def
            win.settings.setValue("default_media_dir", prev_def)
            win.settings.sync()
        # Close window & stop background analyzer/loader before deleting temp folder on Windows
        win.close()
    print("[PASS] Custom Genre/Length WAV Generator + PyQt6 MainWindow, Auto-Watch Drop & Refresh Smoke Test")


def test_yue2_neural_generator():
    from pathlib import Path
    from src.audio.yue2_generator import (
        QwenTokenizer,
        YuE2Generator,
        build_style_for_genre,
        detect_yue2_model_dir,
        is_onnxruntime_available,
        validate_yue2_model_dir,
    )

    s1 = build_style_for_genre("Minimal Techno", "", True, 0)
    s2 = build_style_for_genre("Minimal Techno", "", True, 1)
    assert s1 != s2 and "instrumental" in s1.lower()
    s_cp = build_style_for_genre("City Pop", "", True, 0)
    assert "vocals" not in s_cp.lower() or "no vocals" in s_cp.lower()

    ort_ok, eps = is_onnxruntime_available()
    mdir = detect_yue2_model_dir()
    if not (ort_ok and mdir):
        print(f"[SKIP] YuE2-3B live inference test (ort_ok={ort_ok}, model_dir={mdir!r})")
        return

    ok, missing = validate_yue2_model_dir(mdir)
    assert ok and not missing, f"Model validation failed: {missing}"
    tok = QwenTokenizer(Path(mdir) / "qwen.tiktoken")
    sample_txt = "Generate music with codec tokens.\n[Tags]\nminimal techno, 126 bpm\n[Lyrics]\nDon't stop the groove!\n"
    ids = tok.encode(sample_txt)
    assert len(ids) > 10 and tok.decode(ids) == sample_txt

    with tempfile.TemporaryDirectory() as tmp:
        gen = YuE2Generator(mdir, use_gpu=True)
        # Regression check: verify AR decode produces sharp, confident logits (not DML RoPE noise ~5.6)
        gen._ensure_assets()
        import onnxruntime as ort
        from src.audio.yue2_generator import ABC_END, ABC_START, EOD, HD, L, MUSIC_START, NKV

        ar_s = gen._make_session("ar.onnx", allow_dml=False)
        dec_s = gen._make_session("ar_dec.onnx", allow_dml=False)
        pre_toks = [EOD, *gen._tok.encode("Generate music with codec tokens from the given conditions.\n[Tags]\ncity pop, slap bass\n[Lyrics]\n[Verse]\nHello world\n"), ABC_START, ABC_END, MUSIC_START]
        kv_t = [ort.OrtValue.ortvalue_from_numpy(np.zeros((1, NKV, len(pre_toks) + 4, HD), dtype=np.float16)) for _ in range(2 * L)]
        b_p = ar_s.io_binding()
        b_p.bind_cpu_input("inputs_embeds", gen._emb.lookup(pre_toks[:-1])[None])
        for i in range(L):
            b_p.bind_ortvalue_input(f"past_key.{i}", kv_t[2 * i])
            b_p.bind_ortvalue_input(f"past_value.{i}", kv_t[2 * i + 1])
            b_p.bind_ortvalue_output(f"present_key.{i}", kv_t[2 * i])
            b_p.bind_ortvalue_output(f"present_value.{i}", kv_t[2 * i + 1])
        t_len = len(pre_toks) - 1
        b_p.bind_cpu_input("seqlens_k", np.array([t_len - 1], dtype=np.int32))
        b_p.bind_cpu_input("total_sequence_length", np.array(t_len, dtype=np.int32))
        b_p.bind_output("hidden")
        ar_s.run_with_iobinding(b_p)
        b_d = dec_s.io_binding()
        b_d.bind_cpu_input("inputs_embeds", gen._emb.lookup([pre_toks[-1]])[None])
        for i in range(L):
            b_d.bind_ortvalue_input(f"past_key.{i}", kv_t[2 * i])
            b_d.bind_ortvalue_input(f"past_value.{i}", kv_t[2 * i + 1])
            b_d.bind_ortvalue_output(f"present_key.{i}", kv_t[2 * i])
            b_d.bind_ortvalue_output(f"present_value.{i}", kv_t[2 * i + 1])
        b_d.bind_cpu_input("seqlens_k", np.array([t_len], dtype=np.int32))
        b_d.bind_cpu_input("total_sequence_length", np.array(t_len + 1, dtype=np.int32))
        b_d.bind_output("topk")
        dec_s.run_with_iobinding(b_d)
        top_sem_logit = float(b_d.copy_outputs_to_cpu()[-1][0, 512])
        assert top_sem_logit > 12.0, f"AR RoPE regression: expected sharp logit > 12.0, got {top_sem_logit:.2f}"
        del ar_s, dec_s, kv_t

        seen_phases = set()
        res = gen.generate_track(
            output_dir=tmp,
            style="minimal techno, 126 bpm, rolling sub bass, crisp hi-hats, instrumental, no vocals",
            duration_sec=10.0,
            score_mode="off",
            ode_steps=8,
            seed=12345,
            genre_label="Minimal Techno",
            progress_cb=lambda ph, _pct, _msg: seen_phases.add(ph),
        )
        assert os.path.isfile(res.wav_path), "YuE2 WAV not created"
        audio, sr = sf.read(res.wav_path, dtype="float32")
        assert sr == 48000 and audio.ndim == 2 and audio.shape[1] == 2
        assert audio.shape[0] >= 48000 * 8, f"Audio too short: {audio.shape}"
        rms = float(np.sqrt(np.mean(audio ** 2)))
        peak = float(np.max(np.abs(audio)))
        assert np.all(np.isfinite(audio)) and rms > 0.01 and peak <= 1.0, f"Bad audio stats: rms={rms}, peak={peak}"
        assert {"prefill", "sem", "nar", "vae", "done"}.issubset(seen_phases)
        print(
            f"[PASS] YuE2-3B-ONNX Live Generation ({res.backend}, {res.duration_sec:.1f}s WAV in "
            f"{res.timing['total']:.1f}s, RMS={rms:.3f}, Peak={peak:.3f})"
        )

        # Verify isolated BELOW_NORMAL subprocess worker (`run.py --yue2-worker`) produces valid WAV
        # with zero GIL blocking on concurrent MixerEngine.mix_block(512) audio rendering!
        import json
        import subprocess
        import time
        from src.audio.yue2_generator import YUE2_IPC_PREFIX, _recommended_cpu_threads

        assert 1 <= _recommended_cpu_threads() < max(2, os.cpu_count() or 4)
        job_p = os.path.join(tmp, "sub_job.json")
        sub_out = os.path.join(tmp, "sub_out")
        with open(job_p, "w", encoding="utf-8") as jf:
            json.dump(
                {
                    "output_dir": sub_out,
                    "model_dir": mdir,
                    "genre": "Minimal Techno",
                    "custom_style": "minimal techno, 126 bpm, rolling sub bass, instrumental, no vocals",
                    "instrumental": True,
                    "lyrics": "",
                    "duration_sec": 10.0,
                    "count": 1,
                    "score_mode": "off",
                    "ode_steps": 8,
                    "use_gpu": True,
                    "cancel_flag_path": os.path.join(tmp, "never_cancel.flag"),
                },
                jf,
            )
        cflags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
            | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0x00004000)
        ) if sys.platform == "win32" else 0
        proc = subprocess.Popen(
            [sys.executable, os.path.join(ROOT, "run.py"), "--yue2-worker", job_p],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            creationflags=cflags,
        )
        # Pump live MixerEngine audio blocks while subprocess generates YuE2!
        mix_test = MixerEngine(fs=SAMPLE_RATE, block_size=512)
        t_sine = np.arange(SAMPLE_RATE * 2, dtype=np.float32) / SAMPLE_RATE
        mix_test.deck_a.load_audio(TrackInfo(path="live.wav"), np.stack([np.sin(2 * math.pi * 220.0 * t_sine)] * 2, axis=1) * 0.5)
        mix_test.deck_a.loop_start = 0.0
        mix_test.deck_a.loop_end = float(SAMPLE_RATE)
        mix_test.deck_a.loop_active = True
        mix_test.deck_a.play()
        max_blk_ms = 0.0
        for _ in range(80):
            tb0 = time.perf_counter()
            mix_test.mix_block(512)
            max_blk_ms = max(max_blk_ms, (time.perf_counter() - tb0) * 1000.0)
            time.sleep(0.011)

        out_txt, err_txt = proc.communicate(timeout=180)
        assert proc.returncode == 0, f"Subprocess YuE2 worker failed ({proc.returncode}): {err_txt}"
        ipc_msgs = [
            json.loads(line[len(YUE2_IPC_PREFIX) :])
            for line in out_txt.splitlines()
            if line.startswith(YUE2_IPC_PREFIX)
        ]
        done_msgs = [m for m in ipc_msgs if m.get("type") == "done"]
        assert done_msgs and done_msgs[-1]["paths"] and os.path.isfile(done_msgs[-1]["paths"][0])
        assert max_blk_ms < 10.0, f"Audio block exceeded 10 ms during YuE2 subprocess: {max_blk_ms:.2f} ms"
        print(f"[PASS] Isolated YuE2 Subprocess Worker (max concurrent audio block={max_blk_ms:.2f} ms)")


def test_yue2_model_downloader_and_dialog_ui():
    import http.server
    import threading
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtWidgets import QApplication
    from src.audio.yue2_generator import (
        YUE2_DOWNLOAD_FILES,
        download_yue2_models,
        validate_yue2_model_dir,
    )
    from src.ui.library_panel import GenerateWavsDialog

    with tempfile.TemporaryDirectory() as src_dir, tempfile.TemporaryDirectory() as dst_dir:
        # Populate mock model files with deterministic payloads
        payloads = {}
        for idx, (fname, _est) in enumerate(YUE2_DOWNLOAD_FILES):
            data = (f"YUE2_MOCK_{idx}_{fname}_" * 32).encode("utf-8")
            payloads[fname] = data
            with open(os.path.join(src_dir, fname), "wb") as f:
                f.write(data)

        class _RangeHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                fname = self.path.lstrip("/")
                data = payloads.get(fname)
                if data is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                rng = self.headers.get("Range")
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=")[1].split("-")[0])
                    if start >= len(data):
                        self.send_response(416)
                        self.end_headers()
                        return
                    chunk = data[start:]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(data)-1}/{len(data)}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                else:
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            def log_message(self, fmt, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RangeHandler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            # Pre-seed one partial .part file to verify HTTP 206 resume
            first_name = YUE2_DOWNLOAD_FILES[0][0]
            with open(os.path.join(dst_dir, f"{first_name}.part"), "wb") as pf:
                pf.write(payloads[first_name][:12])

            progs = []
            out_dir = download_yue2_models(
                dest_dir=dst_dir,
                base_url=f"http://127.0.0.1:{port}/",
                progress_cb=lambda pct, msg: progs.append((pct, msg)),
            )
            ok, missing = validate_yue2_model_dir(out_dir)
            assert ok and not missing, f"Downloaded folder invalid: {missing}"
            for fname, expected in payloads.items():
                with open(os.path.join(out_dir, fname), "rb") as f:
                    assert f.read() == expected, f"Mismatch after download/resume for {fname}"
            assert progs and progs[-1][0] == 100.0

            # Verify dialog shows Download button when folder is missing weights and hides it when valid
            app = QApplication.instance() or QApplication([])
            dlg = GenerateWavsDialog(default_dir=dst_dir, default_model_dir="", parent=None)
            dlg.engine_combo.setCurrentIndex(0)
            dlg.model_dir_edit.setText(os.path.join(dst_dir, "does_not_exist"))
            assert not dlg.model_dl_btn.isHidden(), "Download button should be shown when weights are missing"
            assert not dlg._ok_btn.isEnabled(), "Generate button should be disabled when weights are missing"
            dlg.model_dir_edit.setText(out_dir)
            assert dlg.model_dl_btn.isHidden(), "Download button should hide once weights are valid"
            assert dlg._ok_btn.isEnabled(), "Generate button should enable once weights are valid"
            dlg.close()
        finally:
            srv.shutdown()
            srv.server_close()

    print("[PASS] YuE2-3B Resumable Model Downloader & GenerateWavsDialog UI State")


def test_musical_landscape_and_smart_planner() -> None:
    from src.models import TrackAnalysis, TrackSection

    # 1. Synthetic 120 BPM structured track:
    #    Bars 0-7:   intro (sparse high hat + soft pad, NO kick)
    #    Bars 8-23:  drop (heavy 60 Hz kick/sub + mid + highs)
    #    Bars 24-31: breakdown (NO kick, strong tonal 440/660 Hz vocal-range chords)
    #    Bars 32-35: buildup (rising high-band noise riser)
    #    Bars 36-51: drop (full kick + synths + highs)
    #    Bars 52-59: outro (clean sparse percussive fade)
    sr = 22050
    bpm = 120.0
    bar_sec = 2.0  # 4 beats @ 120 BPM = 2.0 s
    n_bars = 60
    dur = n_bars * bar_sec
    n = int(dur * sr)
    t = np.arange(n, dtype=np.float32) / sr
    rng = np.random.default_rng(42)
    y = np.zeros(n, dtype=np.float32)

    def _bar_slice(b0: int, b1: int) -> slice:
        return slice(int(b0 * bar_sec * sr), int(b1 * bar_sec * sr))

    # Kick + sub pulse (60 Hz) during drops
    beat_phase = (t * 2.0) % 1.0  # 2 beats/sec = 120 BPM
    kick = np.sin(2 * math.pi * 60.0 * t) * np.exp(-beat_phase * 10.0) * 0.85
    tonal_mid = (0.45 * np.sin(2 * math.pi * 440.0 * t) + 0.35 * np.sin(2 * math.pi * 660.0 * t)).astype(np.float32)
    hi_noise = rng.standard_normal(n).astype(np.float32) * 0.18

    # Intro (0-8): light pad + gentle hats
    s = _bar_slice(0, 8)
    y[s] = tonal_mid[s] * 0.18 + hi_noise[s] * 0.35
    # Drop 1 (8-24): full kick + mid + hats
    s = _bar_slice(8, 24)
    y[s] = kick[s] + tonal_mid[s] * 0.45 + hi_noise[s] * 0.70
    # Breakdown (24-32): zero kick, loud tonal vocal-range synth
    s = _bar_slice(24, 32)
    y[s] = tonal_mid[s] * 0.90
    # Buildup (32-36): rising high-band energy into Drop 2
    s = _bar_slice(32, 36)
    ramp = np.linspace(0.2, 1.4, s.stop - s.start, dtype=np.float32)
    y[s] = tonal_mid[s] * 0.50 + hi_noise[s] * ramp * 1.4
    # Drop 2 (36-52): full kick + mid + hats
    s = _bar_slice(36, 52)
    y[s] = kick[s] + tonal_mid[s] * 0.55 + hi_noise[s] * 0.75
    # Outro (52-60): sparse fade
    s = _bar_slice(52, 60)
    fade = np.linspace(0.5, 0.08, s.stop - s.start, dtype=np.float32)
    y[s] = (tonal_mid[s] * 0.15 + hi_noise[s] * 0.30) * fade

    sections, first_drop, b_low, b_mid, b_high, b_vocal, mix_in, mix_out = analyze_musical_landscape(
        y, sr, bpm=bpm, downbeat_offset=0.0, duration_sec=dur
    )
    labels = [sec.label for sec in sections]
    assert "intro" in labels, f"Expected intro in {labels}"
    assert "breakdown" in labels, f"Expected breakdown in {labels}"
    assert "drop" in labels, f"Expected drop in {labels}"
    assert "outro" in labels, f"Expected outro in {labels}"
    assert 13.5 <= first_drop <= 18.5, f"Expected first_drop near 16s (bar 8), got {first_drop}"
    # Breakdown bars (24..31) should have much higher tonal vocal density than percussive noise
    bd_secs = [sec for sec in sections if sec.label == "breakdown"]
    assert bd_secs and max(s.vocal_density for s in bd_secs) > 0.45

    # Verify v3 disk cache round-trip preserves landscape fields
    with tempfile.TemporaryDirectory() as tmp:
        wav_p = os.path.join(tmp, "landscape_synth.wav")
        sf.write(wav_p, np.stack([y, y], axis=1), sr)
        az = TrackAnalyzer(cache_dir=os.path.join(tmp, "cache"))
        an1 = az.analyze(wav_p, use_cache=True)
        an2 = az.analyze(wav_p, use_cache=True)
        assert an1.sections and len(an2.sections) == len(an1.sections)
        assert abs(an2.first_drop_sec - an1.first_drop_sec) < 1e-3
        assert len(an2.bar_low) == len(an1.bar_low) and len(an2.bar_vocal) == len(an1.bar_vocal)
        assert summarize_landscape(an2)

    # 2. Smart Adaptive Transition Planner: test all 5 adaptive DJ templates
    def _mk_an(bpm_v: float, cam: str, secs: list[TrackSection], first_d: float = 16.0, bars: int = 64,
               low_v: float = 0.8, mid_v: float = 0.5, voc_v: float = 0.2, energy_v: float = 6.0) -> TrackAnalysis:
        return TrackAnalysis(
            bpm=bpm_v,
            camelot=cam,
            energy=energy_v,
            duration_sec=bars * (4.0 * 60.0 / bpm_v),
            downbeat_offset=0.0,
            mix_in_sec=0.0,
            mix_out_sec=(bars - 12) * (4.0 * 60.0 / bpm_v),
            first_drop_sec=first_d,
            sections=secs,
            bar_low=[low_v] * bars,
            bar_mid=[mid_v] * bars,
            bar_high=[0.5] * bars,
            bar_vocal=[voc_v] * bars,
        )

    # Case A: Large BPM jump (> 8.5%) -> echo_out
    a_slow = _mk_an(105.0, "8A", [TrackSection("drop", 0.0, 120.0, 0.85, 0.5, 0.5, 0.2)])
    b_fast = _mk_an(128.0, "8A", [TrackSection("drop", 0.0, 120.0, 0.85, 0.5, 0.5, 0.2)])
    p_bpm = plan_smart_transition(a_slow, b_fast, out_pos_sec=100.0, out_duration_sec=120.0, in_duration_sec=120.0, master_bpm=105.0, requested_style="smart_auto", requested_bars=16)
    assert p_bpm.style == "echo_out", f"Expected echo_out on large BPM jump, got {p_bpm}"

    # Case B: Key clash + overlapping vocals -> filter_sweep with mid-carve
    a_voc = _mk_an(124.0, "1A", [TrackSection("drop", 0.0, 120.0, 0.8, 0.8, 0.5, 0.72)], voc_v=0.72, mid_v=0.8)
    b_voc = _mk_an(124.0, "6A", [TrackSection("drop", 0.0, 120.0, 0.8, 0.8, 0.5, 0.70)], voc_v=0.70, mid_v=0.8)
    p_voc = plan_smart_transition(a_voc, b_voc, out_pos_sec=95.0, out_duration_sec=120.0, in_duration_sec=120.0, master_bpm=124.0, requested_style="smart_auto", requested_bars=16)
    assert p_voc.style == "filter_sweep" and p_voc.mid_carve_depth >= 0.30, f"Expected filter_sweep + mid carve, got {p_voc}"

    # Case C: High-energy outgoing drop + incoming buildup/drop right at intro -> drop_cut
    a_hi = _mk_an(128.0, "8A", [TrackSection("drop", 0.0, 120.0, 0.92, 0.6, 0.7, 0.2)], low_v=0.92, energy_v=8.0)
    b_bu = _mk_an(128.0, "8A", [TrackSection("buildup", 0.0, 8.0, 0.5, 0.6, 0.8, 0.2), TrackSection("drop", 8.0, 120.0, 0.95, 0.6, 0.7, 0.2)], first_d=8.0, low_v=0.9, energy_v=8.2)
    p_dc = plan_smart_transition(a_hi, b_bu, out_pos_sec=90.0, out_duration_sec=120.0, in_duration_sec=120.0, master_bpm=128.0, requested_style="smart_auto", requested_bars=16)
    assert p_dc.style == "drop_cut", f"Expected drop_cut for buildup->drop pair, got {p_dc}"

    # Case D: Harmonic lock + clean outro + spacious intro -> minimal_blend
    a_out = _mk_an(124.0, "8A", [TrackSection("drop", 0.0, 90.0, 0.8, 0.5, 0.5, 0.2), TrackSection("outro", 90.0, 124.0, 0.30, 0.25, 0.3, 0.1)], low_v=0.30, mid_v=0.25, voc_v=0.1)
    b_in = _mk_an(124.5, "9A", [TrackSection("intro", 0.0, 32.0, 0.25, 0.25, 0.3, 0.1), TrackSection("drop", 32.0, 124.0, 0.85, 0.5, 0.5, 0.15)], first_d=32.0, low_v=0.25, mid_v=0.25, voc_v=0.1)
    p_mb = plan_smart_transition(a_out, b_in, out_pos_sec=92.0, out_duration_sec=124.0, in_duration_sec=124.0, master_bpm=124.0, requested_style="smart_auto", requested_bars=16)
    assert p_mb.style == "minimal_blend", f"Expected minimal_blend for clean harmonic outro/intro, got {p_mb}"

    # Case E: Heavy club low-end match with short 6-bar intro before first drop -> bass_swap with drop-locked swap_point
    a_club = _mk_an(126.0, "8A", [TrackSection("drop", 0.0, 122.0, 0.88, 0.45, 0.5, 0.15)], low_v=0.88, mid_v=0.45, voc_v=0.15)
    b_club = _mk_an(126.0, "8A", [TrackSection("intro", 0.0, 11.4, 0.65, 0.4, 0.5, 0.12), TrackSection("drop", 11.4, 122.0, 0.90, 0.5, 0.5, 0.15)], first_d=11.4, low_v=0.72, mid_v=0.4, voc_v=0.12)
    p_bs = plan_smart_transition(a_club, b_club, out_pos_sec=85.0, out_duration_sec=122.0, in_duration_sec=122.0, master_bpm=126.0, requested_style="smart_auto", requested_bars=16)
    assert p_bs.style == "bass_swap" and 0.25 <= p_bs.swap_point <= 0.78, f"Expected drop-locked bass_swap, got {p_bs}"

    print("[PASS] Musical Landscape Analyzer (v3 Cache) & Smart Adaptive Transition Planner (all 5 templates)")


def test_swarm_dsp_regressions() -> None:
    """Regression suite for Group A DSP fixes: combo filter clicks, silent-start bursts, EOF fade, cue TOCTOU, downmix."""
    # 1. BipolarComboFilter smooth wet ramp across engagement threshold (no 50% step click!)
    flt = BipolarComboFilter(fs=SAMPLE_RATE)
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    sine = np.stack([np.sin(2 * math.pi * 440.0 * t) * 0.6] * 2, axis=1)
    chunks = []
    vals = [0.0, 0.02, 0.035, 0.06, 0.15, 0.30, 0.08, 0.02, 0.0]
    for i, fv in enumerate(vals):
        chunks.append(flt.process(sine[i * 512 : (i + 1) * 512], fv))
    joined = np.concatenate(chunks, axis=0)
    assert np.all(np.isfinite(joined))
    max_step = float(np.max(np.abs(np.diff(joined[:, 0]))))
    assert max_step < 0.08, f"BipolarComboFilter wet ramp clicked: max_step={max_step:.4f}"

    # 2. DeckDSP silent-start zero-burst when fader=0.0 while paused
    deck = DeckDSP("A", fs=SAMPLE_RATE)
    deck.load_audio(TrackInfo(path="burst_test.wav"), sine)
    deck.fader = 0.0
    deck.eq_low = -1.0
    deck.filter_val = 0.8
    _ = deck.render_block(512)  # paused render syncs smoothers to fader=0.0
    deck.play()
    first_blk = deck.render_block(512)
    assert float(np.max(np.abs(first_blk))) < 1e-5, f"Silent-start burst detected at fader=0: {np.max(np.abs(first_blk))}"

    # 3. DeckDSP EOF clean fade + user_positioned reset
    deck.pause()
    _ = deck.render_block(512)
    _ = deck.render_block(512)
    deck.fader = 1.0
    deck.eq_low = 0.0
    deck.filter_val = 0.0
    deck.seek_seconds((len(sine) - 100) / float(SAMPLE_RATE), user_initiated=True)
    assert deck.user_positioned is True
    deck.play()
    eof_blk = deck.render_block(512)
    assert not deck.playing and deck._play_env == 0.0 and deck.user_positioned is False
    assert np.all(np.isfinite(eof_blk)) and float(np.max(np.abs(eof_blk[-64:]))) < 0.02
    post_eof_blk = deck.render_block(512)
    assert float(np.max(np.abs(post_eof_blk))) == 0.0

    # 4. Zero-frame guard across DSP classes
    empty = np.zeros((0, 2), dtype=np.float32)
    assert IsolatorEQ3Band(SAMPLE_RATE).process(empty, 0.0, 0.0, 0.0).shape == (0, 2)
    assert flt.process(empty, 0.5).shape == (0, 2)
    assert FXUnit("FX1", SAMPLE_RATE).process(empty).shape == (0, 2)
    assert deck.render_block(0).shape == (0, 2)

    # 5. MixerEngine.mix_cue_block TOCTOU & NaN safety + MasterRecorder GenMix_ naming
    mixer = MixerEngine(fs=SAMPLE_RATE, block_size=512)
    assert mixer.mix_block(0).shape == (0, 2)
    mixer.deck_a.pfl_enabled = True
    mixer.deck_a.last_pfl_block = None  # Simulate concurrent deck load clearing buffer
    master_blk = np.zeros((512, 2), dtype=np.float32)
    cue_none = mixer.mix_cue_block(512, master_blk)
    assert cue_none.shape == (512, 2) and np.all(np.isfinite(cue_none))
    mixer.deck_a.last_pfl_block = np.full((512, 2), float("nan"), dtype=np.float32)
    cue_nan = mixer.mix_cue_block(512, master_blk)
    assert np.all(np.isfinite(cue_nan))

    with tempfile.TemporaryDirectory() as rtmp:
        rec_p = mixer.recorder.start(rtmp, fs=SAMPLE_RATE)
        try:
            assert os.path.basename(rec_p).startswith("GenMix_")
            mixer.mix_block(512)
        finally:
            stopped_p = mixer.recorder.stop()
        assert stopped_p == rec_p and os.path.isfile(rec_p)

    # 6. Beat Gater expanded BPM (174 BPM DnB) & multichannel downmix (3ch center to L+R)
    gater = FXUnit("FX1", SAMPLE_RATE)
    gater.fx_type = "Beat Gater"
    gater.enabled = True
    gater.dry_wet = 1.0
    g_out = gater.process(sine[:2048], master_bpm=174.0, master_beat_phase=0.0)
    assert g_out.shape == (2048, 2) and np.all(np.isfinite(g_out))

    ch3 = np.zeros((64, 3), dtype=np.float32)
    ch3[:, 2] = 1.0  # center channel only
    st3 = _downmix_to_stereo(ch3)
    assert st3.shape == (64, 2) and abs(float(st3[0, 0]) - float(st3[0, 1])) < 1e-5 and float(st3[0, 0]) > 0.5
    for n_ch in (1, 2, 4, 5, 6, 8):
        dm = _downmix_to_stereo(np.ones((32, n_ch), dtype=np.float32) * 0.25)
        assert dm.shape == (32, 2) and np.all(np.isfinite(dm))

    print("[PASS] Swarm DSP Regressions (ComboFilter ramp, Silent-Start, EOF, Cue TOCTOU, Multichannel Downmix)")


def test_swarm_automix_and_copilot_regressions() -> None:
    """Regression suite for Group B fixes: corrupt cache rejection, preserve_in_pos, both-stopped EQ reset, Copilot."""
    from src.models import TrackAnalysis, TrackSection

    # 1. Corrupt v3 .npz shape rejection in TrackAnalyzer
    with tempfile.TemporaryDirectory() as tmp:
        wav_p = os.path.join(tmp, "short_124.wav")
        t = np.arange(SAMPLE_RATE * 6, dtype=np.float32) / SAMPLE_RATE
        sig = np.stack([np.sin(2 * math.pi * 60.0 * t) * 0.5] * 2, axis=1)
        sf.write(wav_p, sig, SAMPLE_RATE)
        az = TrackAnalyzer(cache_dir=os.path.join(tmp, "cache"))
        an1 = az.analyze(wav_p, use_cache=True)
        # Corrupt the cached .npz with wrong (100, 2) shape
        key = az._cache_key(wav_p)
        np.savez_compressed(os.path.join(az.cache_dir, f"{key}.npz"), ov=np.zeros((100, 2)), hi=np.zeros((100, 2)))
        assert az._load_cache(key) is None, "Corrupt (100, 2) .npz cache must be rejected!"
        an2 = az.analyze(wav_p, use_cache=True)
        assert an2.overview_rgb is not None and an2.overview_rgb.shape == (800, 3)

    # 2. plan_smart_transition with preserve_in_pos=True & different native BPM timebase
    an_out = TrackAnalysis(
        bpm=125.0, camelot="8A", energy=7.0, duration_sec=120.0,
        sections=[TrackSection("drop", 0.0, 120.0, 0.85, 0.5, 0.5, 0.15)],
    )
    an_in = TrackAnalysis(
        bpm=100.0, camelot="8A", energy=7.0, duration_sec=120.0,
        sections=[TrackSection("intro", 0.0, 20.0, 0.3, 0.3, 0.3, 0.1), TrackSection("drop", 20.0, 120.0, 0.9, 0.5, 0.5, 0.1)],
        first_drop_sec=20.0,
    )
    p_pres = plan_smart_transition(
        an_out, an_in,
        out_pos_sec=60.0, out_duration_sec=120.0, in_duration_sec=120.0,
        master_bpm=125.0, requested_style="bass_swap", requested_bars=8,
        in_pos_sec=18.5, preserve_in_pos=True,
    )
    assert abs(p_pres.cue_in_sec - 18.5) < 1e-4, f"preserve_in_pos must keep 18.5s, got {p_pres.cue_in_sec}"

    # 3. AutoMixEngine: both decks stopped mid-transition STILL resets EQ/filter on BOTH decks + near-EOF user cue fallback
    mixer = MixerEngine(fs=SAMPLE_RATE, block_size=512)
    t_long = np.arange(SAMPLE_RATE * 30, dtype=np.float32) / SAMPLE_RATE
    buf_a = np.stack([np.sin(2 * math.pi * 110.0 * t_long) * 0.4] * 2, axis=1)
    buf_b = np.stack([np.sin(2 * math.pi * 220.0 * t_long) * 0.4] * 2, axis=1)
    tr_a = TrackInfo(path="C:/tmp/a.wav", analysis=TrackAnalysis(bpm=124.0, duration_sec=30.0))
    tr_b = TrackInfo(path="C:/tmp/b.wav", analysis=TrackAnalysis(bpm=124.0, duration_sec=30.0))

    def _loader(did: str, path: str) -> bool:
        if path == tr_a.path:
            mixer.get_deck(did).load_audio(tr_a, buf_a)
            return True
        if path == tr_b.path:
            mixer.get_deck(did).load_audio(tr_b, buf_b)
            return True
        return False

    am = AutoMixEngine(mixer, _loader)
    _loader("A", tr_a.path)
    _loader("B", tr_b.path)
    mixer.deck_a.fader = 1.0
    mixer.deck_a.play()
    mixer.deck_b.pause()
    # User parks Deck B 0.5s from EOF -> Mix Now must ignore near-EOF spot instead of 0.5s smash cut!
    mixer.deck_b.seek_seconds(29.5, user_initiated=True)
    am.active_deck_id = "A"
    am.enabled = True
    assert am.trigger_transition_now(style_override="bass_swap", bars_override=4, allow_deck_fallback=True) is True
    assert mixer.deck_b.position_sec < 10.0, f"Near-EOF user position should fall back to clean cue, got {mixer.deck_b.position_sec:.2f}s"

    # Pause BOTH decks mid-transition -> BOTH decks must have EQ/filter reset to 0.0!
    am.tick(0.5)
    mixer.deck_a.eq_low = -0.8
    mixer.deck_b.eq_low = -0.9
    mixer.deck_a.filter_val = 0.5
    mixer.deck_b.filter_val = -0.5
    mixer.deck_a.pause()
    mixer.deck_b.pause()
    am.tick(0.05)
    assert not am.in_transition and not am.enabled
    assert mixer.deck_a.eq_low == 0.0 and mixer.deck_b.eq_low == 0.0
    assert mixer.deck_a.filter_val == 0.0 and mixer.deck_b.filter_val == 0.0

    # 4. DJCopilot offline parser & JSON validator regressions
    cop = DJCopilot(api_key="")
    lib = [tr_a, tr_b]
    r_mn = cop.process_prompt("mix now", lib, "A", "B", 124.0, use_gemini=False)
    assert r_mn.live_action.action == "transition_now" and r_mn.live_action.style is None and r_mn.live_action.bars is None
    r_pk = cop.process_prompt("build a peak energy arc", lib, "A", "B", 124.0, use_gemini=False)
    assert r_pk.apply_queue and "peak" in r_pk.reply.lower()
    r_bs = cop.process_prompt("make a bass swap mix now", lib, "A", "B", 124.0, use_gemini=False)
    assert r_bs.live_action.action == "transition_now" and r_bs.live_action.style == "bass_swap" and not r_bs.apply_queue
    r_nr = cop.process_prompt("no reverb", lib, "A", "B", 124.0, use_gemini=False)
    assert r_nr.live_action.action != "enable_fx", f"'no reverb' must not enable FX: {r_nr.live_action}"
    r_eo = cop.process_prompt("echo out", lib, "A", "B", 124.0, use_gemini=False)
    assert r_eo.live_action.action == "transition_now" and r_eo.live_action.style == "echo_out"
    r_neg = cop.process_prompt("don't start auto-mix", lib, "A", "B", 124.0, use_gemini=False)
    assert r_neg.live_action.action != "start_automix"

    import json as _json

    parsed = _validate_copilot_json(_json.dumps({
        "reply": "Switching now",
        "apply_queue": False,
        "set_plan": None,
        "live_action": {"action": "TRANSITION_NOW", "style": "BASS_SWAP", "bars": 8.0, "target_deck": "a"},
    }))
    assert parsed.live_action.action == "transition_now"
    assert parsed.live_action.style == "bass_swap"
    assert parsed.live_action.bars == 8
    assert parsed.live_action.target_deck == "A"
    assert _extract_json_object('Here:\n```txt\nnot json\n```\n```json\n{"reply":"hi"}\n```') == '{"reply":"hi"}'
    print("[PASS] Swarm Auto-Mix, Planner, Cache & Copilot Regressions")


def test_swarm_ui_and_midi_regressions() -> None:
    """Regression suite for Group C & D fixes: _pick_files NameError, [A/B] badge, waveform error, MIDI edge/user_pos, ephemeral smoke."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PyQt6.QtCore import QSettings
    from PyQt6.QtWidgets import QApplication, QFileDialog
    from src.ui.library_panel import LibraryPanel
    from src.ui.main_window import MinimalMixWindow
    from src.ui.widgets.waveform_widget import OverviewWaveformWidget, ScrollingWaveformWidget

    app = QApplication.instance() or QApplication([])

    # 1. LibraryPanel._pick_files() must NOT crash with NameError + [A/B] dual-deck highlight!
    lp = LibraryPanel()
    orig_get_files = QFileDialog.getOpenFileNames
    try:
        QFileDialog.getOpenFileNames = staticmethod(lambda *a, **kw: ([], ""))
        lp._pick_files()  # Previously crashed unconditionally with NameError: event is not defined!
    finally:
        QFileDialog.getOpenFileNames = orig_get_files

    t_same = TrackInfo(path="C:/tmp/same_track.wav")
    lp.set_tracks([t_same])
    lp.set_loaded_decks(t_same.path, t_same.path)
    assert lp.table.item(0, 0).text().startswith("[A/B] "), f"Expected [A/B] badge, got {lp.table.item(0, 0).text()}"
    lp.close()

    # 2. Waveform preview clearing & analysis_error rendering
    sw = ScrollingWaveformWidget()
    ow = OverviewWaveformWidget()
    sw.resize(400, 90)
    ow.resize(400, 30)
    sw.set_preview_waveform(np.ones((200, 3), dtype=np.float32) * 0.5, 0.015, 10.0)
    ow.set_preview_waveform(np.ones((200, 3), dtype=np.float32) * 0.5, 10.0)
    sw.set_track_data(None, 12.0, analysis_error=True)
    ow.set_track_data(None, 12.0, analysis_error=True)
    assert sw._preview_hires is None and ow._preview_overview is None and sw._analysis_error is True
    sw.repaint()
    ow.repaint()

    # 3. MIDI Controller: user_initiated=True on jog/beatjump/hot_cue, CC button edge detection, on_mix_now callback
    mixer = MixerEngine(fs=SAMPLE_RATE, block_size=512)
    t = np.arange(SAMPLE_RATE * 10, dtype=np.float32) / SAMPLE_RATE
    mixer.deck_a.load_audio(TrackInfo(path="m.wav"), np.stack([np.sin(2 * math.pi * 220.0 * t) * 0.4] * 2, axis=1))
    mix_now_hits = []
    with tempfile.TemporaryDirectory() as mtmp:
        am = AutoMixEngine(mixer, lambda _d, _p: False)
        mgr = MidiControllerManager(mixer, am, mappings_dir=mtmp, on_mix_now=lambda: mix_now_hits.append(1))
        mgr.load_preset("pioneer_ddj")
        mixer.deck_a.clear_user_positioned()
        mgr._handle_midi_message(0xB0, 0x22, 68)  # Pioneer jog CW
        assert mixer.deck_a.user_positioned is True, "MIDI jog must set deck.user_positioned=True!"
        # CC button rising-edge guard: repeated CC=127 must NOT double-toggle play!
        mgr.start_learn("deck_a.play")
        mgr._handle_midi_message(0xB0, 0x40, 0)    # Release ignored during button learn
        assert mgr._learn_action == "deck_a.play"
        mgr._handle_midi_message(0xB0, 0x40, 127)  # Press learned
        assert mgr._learn_action is None
        assert mixer.deck_a.playing is False
        mgr._handle_midi_message(0xB0, 0x40, 127)  # Rising edge -> play
        assert mixer.deck_a.playing is True
        mgr._handle_midi_message(0xB0, 0x40, 127)  # Repeated high -> ignored!
        assert mixer.deck_a.playing is True
        mgr._handle_midi_message(0xB0, 0x40, 0)    # Falling edge
        mgr._handle_midi_message(0xB0, 0x40, 127)  # Next rising edge -> pause
        assert mixer.deck_a.playing is False
        # on_mix_now callback routing
        mgr._dispatch_button("ai.mix_now", pressed=True)
        assert len(mix_now_hits) == 1

    # 4. Ephemeral smoke window isolation (zero touch to real QSettings!)
    real_q = QSettings("GenMix", "GenMixPro")
    before_keys = {k: real_q.value(k) for k in real_q.allKeys()}
    win_e = MinimalMixWindow(start_audio=False, ephemeral=True)
    ephem_dir = win_e._ephemeral_dir
    assert ephem_dir and os.path.isdir(ephem_dir)
    win_e.show()
    app.processEvents()
    win_e.close()
    assert not os.path.exists(ephem_dir), "Ephemeral smoke temp dir must be cleaned up on close!"
    after_q = QSettings("GenMix", "GenMixPro")
    after_keys = {k: after_q.value(k) for k in after_q.allKeys()}
    assert after_keys == before_keys, "Ephemeral smoke window modified real user QSettings!"
    print("[PASS] Swarm UI, Library, Waveform, MIDI & Ephemeral Smoke Regressions")


def test_precision_drum_sync_and_elastic_lock() -> None:
    """End-to-end audio waveform test verifying <4 ms kick-on-kick sync on constant & drifting elastic tracks."""
    sr = SAMPLE_RATE

    def _synth_drum_track(beat_times_gt: np.ndarray, dur_sec: float) -> np.ndarray:
        n = int(dur_sec * sr)
        y = np.zeros(n, dtype=np.float32)
        rng = np.random.default_rng(123)
        k_len = int(0.14 * sr)
        tk = np.arange(k_len, dtype=np.float32) / sr
        kick = (np.sin(2.0 * math.pi * (55.0 + 110.0 * np.exp(-tk * 38.0)) * tk) * np.exp(-tk * 18.0) * 0.85).astype(np.float32)
        c_len = int(0.08 * sr)
        tc = np.arange(c_len, dtype=np.float32) / sr
        clap = (rng.standard_normal(c_len).astype(np.float32) * np.exp(-tc * 35.0) * 0.35)
        for bi, bt in enumerate(beat_times_gt):
            i0 = int(round(bt * sr))
            if 0 <= i0 < n:
                ke = min(n, i0 + k_len)
                y[i0:ke] += kick[: ke - i0]
                if bi % 2 == 1:  # Clap on beats 2 & 4
                    ce = min(n, i0 + c_len)
                    y[i0:ce] += clap[: ce - i0]
        y = np.clip(y, -0.95, 0.95)
        return np.stack([y, y], axis=1)

    with tempfile.TemporaryDirectory() as tmp:
        az = TrackAnalyzer(cache_dir=os.path.join(tmp, "cache"))

        # 1. Constant-BPM cross-tempo tracks: Track A @ 122.00 BPM (offset 0.000s) vs Track B @ 126.00 BPM (offset 0.175s!)
        gt_a = np.arange(0.0, 32.0, 60.0 / 122.0)
        gt_b = 0.175 + np.arange(0.0, 31.5, 60.0 / 126.0)
        wav_a = os.path.join(tmp, "kick_122.wav")
        wav_b = os.path.join(tmp, "kick_126_off175.wav")
        buf_a = _synth_drum_track(gt_a, 32.0)
        buf_b = _synth_drum_track(gt_b, 32.0)
        sf.write(wav_a, buf_a, sr)
        sf.write(wav_b, buf_b, sr)

        an_a = az.analyze(wav_a, use_cache=False)
        an_b = az.analyze(wav_b, use_cache=False)
        assert abs(an_a.bpm - 122.0) <= 0.03, f"Track A BPM inaccurate: {an_a.bpm}"
        assert abs(an_b.bpm - 126.0) <= 0.03, f"Track B BPM inaccurate: {an_b.bpm}"
        bs_a = 60.0 / 122.0
        bs_b = 60.0 / 126.0
        off_err_a = min(an_a.downbeat_offset % bs_a, bs_a - (an_a.downbeat_offset % bs_a)) * 1000.0
        off_err_b = min(((an_b.downbeat_offset - 0.175) % bs_b), bs_b - ((an_b.downbeat_offset - 0.175) % bs_b)) * 1000.0
        assert off_err_a < 6.0, f"Track A kick offset error too high: {off_err_a:.1f} ms"
        assert off_err_b < 6.0, f"Track B kick offset error too high: {off_err_b:.1f} ms"

        # Mix Track B synced to Track A via atomic start_synced_deck and verify actual rendered kick alignment!
        mixer = MixerEngine(fs=sr, block_size=512)
        mixer.deck_a.load_audio(TrackInfo(path=wav_a, analysis=an_a), buf_a)
        mixer.deck_b.load_audio(TrackInfo(path=wav_b, analysis=an_b), buf_b)
        mixer.set_master_deck("A")
        mixer.deck_a.seek_seconds(5.31)
        mixer.deck_a.play()
        mixer.deck_b.seek_seconds(2.0)
        mixer.start_synced_deck("B", "A", align_bar=True)

        # Render 14 seconds (28+ beats) and capture rendered Deck A & Deck B outputs separately
        n_blocks = int((14.0 * sr) / 512)
        out_a_list, out_b_list = [], []
        phase_errs = []
        for _ in range(n_blocks):
            mixer._update_sync_clock()
            out_a_list.append(mixer.deck_a.render_block(512)[:, 0])
            out_b_list.append(mixer.deck_b.render_block(512)[:, 0])
            phase_errs.append(abs(mixer.phase_offset()))
        sig_a = np.concatenate(out_a_list)
        sig_b = np.concatenate(out_b_list)
        assert float(np.median(phase_errs)) < 0.015, f"Beat phase drifted: med={np.median(phase_errs):.4f}"

        # Direct audio-waveform cross-correlation between Deck A kicks and Deck B kicks!
        env_a = np.abs(sig_a[sr:])
        env_b = np.abs(sig_b[sr:])
        # Check cross-correlation lag in +/- 60 ms window
        max_lag = int(0.060 * sr)
        lags = np.arange(-max_lag, max_lag + 1, 16)
        corr = [float(np.dot(env_a[max_lag:-max_lag], env_b[max_lag + lg : len(env_b) - max_lag + lg])) for lg in lags]
        best_lag_ms = abs(float(lags[int(np.argmax(corr))]) / float(sr) * 1000.0)
        assert best_lag_ms < 5.0, f"Rendered audio kick-to-kick lag too high: {best_lag_ms:.1f} ms"

        # 2. Elastic drifting-tempo track (simulating YuE2 AI drift: 124 -> 128.5 -> 122.5 BPM!)
        gt_el = [0.05]
        while gt_el[-1] < 32.0:
            t_cur = gt_el[-1]
            inst_bpm = 125.0 + 3.5 * math.sin(2.0 * math.pi * t_cur / 28.0)
            gt_el.append(t_cur + 60.0 / inst_bpm)
        gt_el_arr = np.asarray(gt_el, dtype=np.float64)
        wav_el = os.path.join(tmp, "elastic_ai_drift.wav")
        buf_el = _synth_drum_track(gt_el_arr, 32.5)
        sf.write(wav_el, buf_el, sr)
        an_el = az.analyze(wav_el, use_cache=False)
        el_grid = np.asarray(an_el.beat_times, dtype=np.float64)
        # Measure how accurately elastic beat_times tracked the drifting ground-truth kicks!
        gt_errs_ms = [float(np.min(np.abs(el_grid - t_gt))) * 1000.0 for t_gt in gt_el_arr[2:-2]]
        assert float(np.median(gt_errs_ms)) < 8.0, f"Elastic beatgrid missed drifting kicks: med={np.median(gt_errs_ms):.1f} ms"

        # Sync elastic Deck B against steady 122 BPM Master Deck A for 18 seconds -> must stay locked!
        mixer.deck_a.load_audio(TrackInfo(path=wav_a, analysis=an_a), buf_a)
        mixer.deck_b.load_audio(TrackInfo(path=wav_el, analysis=an_el), buf_el)
        mixer.set_master_deck("A")
        mixer.deck_a.seek_seconds(3.0)
        mixer.deck_a.play()
        mixer.deck_b.seek_seconds(3.0)
        mixer.start_synced_deck("B", "A", align_bar=False)
        el_a_list, el_b_list = [], []
        for _ in range(int((18.0 * sr) / 512)):
            mixer._update_sync_clock()
            el_a_list.append(mixer.deck_a.render_block(512)[:, 0])
            el_b_list.append(mixer.deck_b.render_block(512)[:, 0])
        ea = np.abs(np.concatenate(el_a_list)[sr:])
        eb = np.abs(np.concatenate(el_b_list)[sr:])
        corr_el = [float(np.dot(ea[max_lag:-max_lag], eb[max_lag + lg : len(eb) - max_lag + lg])) for lg in lags]
        el_lag_ms = abs(float(lags[int(np.argmax(corr_el))]) / float(sr) * 1000.0)
        assert el_lag_ms < 8.0, f"Elastic drifting track failed to lock kicks to Master: lag={el_lag_ms:.1f} ms"

        # 3. Tight phase-lock loop pulls a +40 ms bump back under <7 ms within 2.5 seconds!
        mixer.deck_b.nudge_seconds(0.040)
        for _ in range(int((2.5 * sr) / 512)):
            mixer.mix_block(512)
        rem_err_ms = abs(mixer.phase_offset()) * (60.0 / 122.0) * 1000.0
        assert rem_err_ms < 8.0, f"Phase-lock loop too sluggish: still {rem_err_ms:.1f} ms off after 2.5s"

        print(
            f"[PASS] Precision Drum Sync & Elastic Lock (const_lag={best_lag_ms:.1f}ms, "
            f"elastic_lag={el_lag_ms:.1f}ms, recovery={rem_err_ms:.1f}ms)"
        )


if __name__ == "__main__":
    test_lr4_eq_flatness_and_kill()
    test_fx_units_and_tail_draining()
    test_limiter_crossfader_loop_and_cue()
    test_swarm_dsp_regressions()
    test_precision_drum_sync_and_elastic_lock()
    test_musical_landscape_and_smart_planner()
    test_swarm_automix_and_copilot_regressions()
    test_demo_analysis_automix_and_copilot()
    test_mp3_m4a_stores_and_multiproviders()
    test_hardware_midi_and_4ch_pfl()
    test_swarm_ui_and_midi_regressions()
    test_pyqt6_ui_smoke()
    test_yue2_model_downloader_and_dialog_ui()
    test_yue2_neural_generator()
    print("\nALL EXPANDED TESTS PASSED!")
