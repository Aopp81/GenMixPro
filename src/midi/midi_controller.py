"""Hardware DJ MIDI Controller Engine:
- Bridges WinMM MIDI Input/Output <-> MixerEngine & AutoMixEngine
- Handles 7-bit CC, 14-bit Pioneer MSB+LSB CC, Relative Jog Wheels, and Note On/Off
- Supports Interactive MIDI Learn, JSON custom mapping persistence, and real-time LED Feedback
"""

from __future__ import annotations

import json
import os
from typing import Callable, Dict, List, Optional, Tuple
from PyQt6.QtCore import QObject, pyqtSignal

from ..ai.automix_engine import AutoMixEngine
from ..audio.mixer_engine import MixerEngine
from .presets import ACTION_KIND_MAP, CONTROLLER_PRESETS, MidiBinding
from .winmm_midi import WinMMMidiIn, WinMMMidiOut, list_midi_inputs, list_midi_outputs


class MidiControllerManager(QObject):
    """Thread-safe Qt bridge translating raw USB-MIDI hardware messages into live DJ actions & LEDs."""

    rawMessageReceived = pyqtSignal(int, int, int)       # (status, data1, data2) marshalled to GUI thread!
    activityPulse = pyqtSignal(str)                      # Human-readable short monitor line
    learnedBinding = pyqtSignal(str, object)             # (action_id, MidiBinding)
    hotCuesChanged = pyqtSignal(str)                     # (deck_id) emitted when MIDI sets a new hot cue

    def __init__(
        self,
        mixer: MixerEngine,
        automix: AutoMixEngine,
        mappings_dir: str,
        on_automix_toggle: Optional[Callable[[], None]] = None,
        on_mix_now: Optional[Callable[[], None]] = None,
        parent: QObject | None = None,
    ) -> None:
        super().__init__(parent)
        self.mixer = mixer
        self.automix = automix
        self.mappings_dir = mappings_dir
        self._on_automix_toggle = on_automix_toggle
        self._on_mix_now = on_mix_now

        self.midi_in = WinMMMidiIn(self._on_winmm_callback)
        self.midi_out = WinMMMidiOut()

        self.preset_key: str = "pioneer_ddj"
        self.bindings: Dict[str, MidiBinding] = {}
        self._cc_msb_cache: Dict[Tuple[int, int], int] = {}
        self._cc_lsb_cache: Dict[Tuple[int, int], int] = {}
        self._cc_btn_state: Dict[str, bool] = {}
        self._learn_action: Optional[str] = None
        self._last_led_state: Dict[Tuple[int, int], int] = {}

        # Marshal WinMM background callback safely onto Qt event loop
        self.rawMessageReceived.connect(self._handle_midi_message)

        self.load_preset("pioneer_ddj")

    # ------------------------------------------------------------------
    # Device & Preset Management
    # ------------------------------------------------------------------
    @staticmethod
    def list_inputs() -> List[Tuple[int, str]]:
        return list_midi_inputs()

    @staticmethod
    def list_outputs() -> List[Tuple[int, str]]:
        return list_midi_outputs()

    def connect_input(self, device_id: int, device_name: str) -> Tuple[bool, str]:
        return self.midi_in.open(device_id, device_name)

    def connect_output(self, device_id: int, device_name: str) -> Tuple[bool, str]:
        self._last_led_state.clear()
        return self.midi_out.open(device_id, device_name)

    def _clear_all_leds(self) -> None:
        if self.midi_out.is_open:
            for (ch, note), vel in list(self._last_led_state.items()):
                if vel != 0:
                    self.midi_out.send_note(ch, note, 0)
        self._last_led_state.clear()

    def disconnect_all(self) -> None:
        self._clear_all_leds()
        self.midi_in.close()
        self.midi_out.close()

    def load_preset(self, preset_key: str) -> None:
        self._clear_all_leds()
        self.preset_key = preset_key if preset_key in CONTROLLER_PRESETS else "pioneer_ddj"
        _label, default_list = CONTROLLER_PRESETS[self.preset_key]
        self.bindings = {b.action: MidiBinding.from_dict(b.to_dict()) for b in default_list}
        self._cc_msb_cache.clear()
        self._cc_lsb_cache.clear()
        self._cc_btn_state.clear()

    def save_custom_mapping(self, filepath: Optional[str] = None) -> str:
        os.makedirs(self.mappings_dir, exist_ok=True)
        path = filepath or os.path.join(self.mappings_dir, "user_midi_mapping.json")
        payload = {
            "preset": self.preset_key,
            "bindings": [b.to_dict() for b in self.bindings.values()],
        }
        tmp_path = path + ".tmp"
        try:
            with open(tmp_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            os.replace(tmp_path, path)
        except Exception:
            try:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            except OSError:
                pass
            raise
        return path

    def load_custom_mapping(self, filepath: Optional[str] = None) -> bool:
        path = filepath or os.path.join(self.mappings_dir, "user_midi_mapping.json")
        if not os.path.isfile(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            new_preset = str(data.get("preset", "custom"))
            new_bindings: Dict[str, MidiBinding] = {}
            for raw in data.get("bindings", []):
                b = MidiBinding.from_dict(raw)
                new_bindings[b.action] = b
            self._clear_all_leds()
            self.preset_key = new_preset
            self.bindings = new_bindings
            self._cc_msb_cache.clear()
            self._cc_lsb_cache.clear()
            self._cc_btn_state.clear()
            return True
        except Exception:
            return False

    def clear_binding(self, action_id: str) -> None:
        self._cc_btn_state.pop(action_id, None)
        old = self.bindings.pop(action_id, None)
        if old is not None and old.msg_type == "note" and self.midi_out.is_open:
            key = (old.channel, old.number)
            if self._last_led_state.pop(key, 0) != 0:
                self.midi_out.send_note(old.channel, old.number, 0)

    def start_learn(self, action_id: str) -> None:
        self._learn_action = action_id

    def cancel_learn(self) -> None:
        self._learn_action = None

    # ------------------------------------------------------------------
    # WinMM Real-Time Callback -> Qt Main Thread
    # ------------------------------------------------------------------
    def _on_winmm_callback(self, status: int, data1: int, data2: int) -> None:
        # Ignore active sensing / MIDI clock spam (0xF8..0xFF)
        if status >= 0xF0:
            return
        self.rawMessageReceived.emit(status, data1, data2)

    def _handle_midi_message(self, status: int, data1: int, data2: int) -> None:
        msg_kind = status & 0xF0
        ch = (status & 0x0F) + 1  # 1..16

        if msg_kind == 0x90:
            kind_str = "NOTE ON" if data2 > 0 else "NOTE OFF"
            self.activityPulse.emit(f"Ch {ch} · {kind_str} {data1} (0x{data1:02X}) · vel {data2}")
        elif msg_kind == 0x80:
            self.activityPulse.emit(f"Ch {ch} · NOTE OFF {data1} (0x{data1:02X})")
        elif msg_kind == 0xB0:
            self.activityPulse.emit(f"Ch {ch} · CC {data1} (0x{data1:02X}) · val {data2}")
        else:
            return

        # 1. Interactive MIDI Learn Capture (validates message type against action kind)
        if self._learn_action is not None:
            act_kind = ACTION_KIND_MAP.get(self._learn_action, "continuous")
            if msg_kind == 0x90 and data2 > 0 and act_kind == "button":
                learned = self._learn_action
                self.clear_binding(learned)
                b = MidiBinding(action=learned, msg_type="note", channel=ch, number=data1)
                self.bindings[learned] = b
                self._learn_action = None
                self.learnedBinding.emit(learned, b)
                return
            elif msg_kind == 0xB0:
                if act_kind == "button" and data2 < 64:
                    return
                learned = self._learn_action
                self.clear_binding(learned)
                mtype = "jog" if act_kind == "jog" else "cc"
                jmode = "twos_comp" if self.preset_key in ("numark_mixtrack", "denon_dj") else "offset64"
                b = MidiBinding(action=learned, msg_type=mtype, channel=ch, number=data1, jog_mode=jmode)
                self.bindings[learned] = b
                self._learn_action = None
                self.learnedBinding.emit(learned, b)
                return
            return

        # 2. Dispatch against active bindings
        for b in self.bindings.values():
            if b.channel != ch:
                continue

            if b.msg_type == "note" and b.number == data1:
                if msg_kind == 0x90:
                    self._dispatch_button(b.action, pressed=(data2 > 0))
                elif msg_kind == 0x80:
                    self._dispatch_button(b.action, pressed=False)

            elif b.msg_type == "cc" and msg_kind == 0xB0 and b.number == data1:
                if ACTION_KIND_MAP.get(b.action) == "button":
                    is_down = data2 >= 64
                    prev = self._cc_btn_state.get(b.action, False)
                    if is_down != prev:
                        self._cc_btn_state[b.action] = is_down
                        self._dispatch_button(b.action, pressed=is_down)
                else:
                    norm = data2 / 127.0
                    if b.invert:
                        norm = 1.0 - norm
                    self._dispatch_continuous(b.action, norm)

            elif b.msg_type == "cc14" and msg_kind == 0xB0:
                lsb_cc = b.lsb_number if b.lsb_number is not None else (b.number + 32)
                key = (ch, b.number)
                if data1 == b.number:
                    self._cc_msb_cache[key] = data2
                    # Only dispatch on MSB alone before any LSB has been seen (avoids MSB/LSB sawtooth glitches!)
                    if key not in self._cc_lsb_cache:
                        val14 = (data2 << 7) | (127 if data2 == 127 else 0)
                        norm = val14 / 16383.0
                        if b.invert:
                            norm = 1.0 - norm
                        self._dispatch_continuous(b.action, norm)
                elif data1 == lsb_cc:
                    self._cc_lsb_cache[key] = data2
                    msb = self._cc_msb_cache.get(key, 0)
                    val14 = (msb << 7) | data2
                    norm = val14 / 16383.0
                    if b.invert:
                        norm = 1.0 - norm
                    self._dispatch_continuous(b.action, norm)

            elif b.msg_type == "jog" and msg_kind == 0xB0 and b.number == data1:
                if b.jog_mode == "twos_comp":
                    # Numark / Denon 7-bit two's complement (1..63 = CW, 127..65 = CCW)
                    delta = data2 if data2 < 64 else (data2 - 128)
                else:
                    # Pioneer / Traktor 64-centered (>64 = CW, <64 = CCW)
                    delta = data2 - 64
                if delta != 0:
                    self._dispatch_jog(b.action, delta)

    # ------------------------------------------------------------------
    # Action Dispatchers
    # ------------------------------------------------------------------
    def _dispatch_button(self, action: str, pressed: bool) -> None:
        if action.startswith("deck_a.") or action.startswith("deck_b."):
            deck_id = "A" if action.startswith("deck_a.") else "B"
            deck = self.mixer.get_deck(deck_id)
            sub = action.split(".", 1)[1]

            if sub == "cue":
                if pressed:
                    deck.cue_press()
                else:
                    deck.cue_release()
                return

            if not pressed:
                return

            if sub == "play":
                deck.toggle_play()
            elif sub == "back_to_start":
                deck.seek_seconds(0.0, user_initiated=True)
            elif sub == "sync":
                if deck.sync_enabled:
                    deck.sync_enabled = False
                    deck.phase_nudge = 0.0
                else:
                    self.mixer.sync_deck(deck_id, align_phase=True)
            elif sub == "loop_toggle":
                deck.set_loop()
            elif sub == "loop_half":
                deck.resize_loop(0.5)
            elif sub == "loop_double":
                deck.resize_loop(2.0)
            elif sub == "beatjump_back":
                deck.beatjump(-4.0, user_initiated=True)
            elif sub == "beatjump_fwd":
                deck.beatjump(4.0, user_initiated=True)
            elif sub == "kill_low":
                deck.kill_low = not deck.kill_low
            elif sub == "pfl":
                deck.pfl_enabled = not deck.pfl_enabled
            elif sub.startswith("hot_cue_"):
                try:
                    idx = int(sub.split("_")[-1]) - 1
                except ValueError:
                    return
                had = idx in deck.hot_cues
                deck.trigger_hot_cue(idx, auto_play=True, user_initiated=True)
                if not had and idx in deck.hot_cues:
                    self.hotCuesChanged.emit(deck_id)
            return

        if not pressed:
            return
        if action == "fx1.toggle":
            self.mixer.fx1.enabled = not self.mixer.fx1.enabled
        elif action == "fx2.toggle":
            self.mixer.fx2.enabled = not self.mixer.fx2.enabled
        elif action == "ai.mix_now":
            if self._on_mix_now is not None:
                self._on_mix_now()
            else:
                self.automix.trigger_transition_now()
        elif action == "ai.toggle_automix" and self._on_automix_toggle is not None:
            self._on_automix_toggle()

    def _dispatch_continuous(self, action: str, norm: float) -> None:
        norm = max(0.0, min(1.0, float(norm)))
        bipolar = (norm * 2.0) - 1.0  # -1.0 .. +1.0
        # Center detent snap within ±1.5%
        if abs(bipolar) < 0.015:
            bipolar = 0.0

        if action.startswith("deck_a.") or action.startswith("deck_b."):
            deck_id = "A" if action.startswith("deck_a.") else "B"
            deck = self.mixer.get_deck(deck_id)
            sub = action.split(".", 1)[1]

            if sub == "fader":
                if self.automix.in_transition:
                    self.automix.stop()
                deck.fader = norm
            elif sub == "gain":
                deck.gain_db = bipolar * 12.0
            elif sub == "eq_high":
                deck.eq_high = bipolar
            elif sub == "eq_mid":
                deck.eq_mid = bipolar
            elif sub == "eq_low":
                deck.eq_low = bipolar
            elif sub == "filter":
                deck.filter_val = bipolar
            elif sub == "pitch":
                deck.pitch_percent = bipolar * deck.pitch_range
                deck.sync_enabled = False
            return

        if action == "mixer.crossfader":
            if self.automix.in_transition:
                self.automix.stop()
            self.mixer.crossfader = bipolar
        elif action == "mixer.master_vol":
            self.mixer.master_volume = norm * 1.2
        elif action == "fx1.dry_wet":
            self.mixer.fx1.dry_wet = norm
        elif action == "fx2.dry_wet":
            self.mixer.fx2.dry_wet = norm

    def _dispatch_jog(self, action: str, delta: int) -> None:
        deck_id = "A" if action.startswith("deck_a.") else "B"
        deck = self.mixer.get_deck(deck_id)
        if not deck.is_loaded:
            return
        # Fine vinyl/platter nudge: smaller step while playing for tight beatmatch, larger when paused for scrub!
        step_sec = 0.008 if deck.playing else 0.035
        deck.nudge_seconds(delta * step_sec, user_initiated=True)

    # ------------------------------------------------------------------
    # Hardware LED Feedback Sync (call at ~10 Hz; sends ONLY on changes!)
    # ------------------------------------------------------------------
    def sync_leds(self) -> None:
        if not self.midi_out.is_open:
            return

        for action, b in self.bindings.items():
            if b.msg_type != "note":
                continue
            lit: Optional[bool] = None
            if action.startswith("deck_a.") or action.startswith("deck_b."):
                d = self.mixer.deck_a if action.startswith("deck_a.") else self.mixer.deck_b
                sub = action.split(".", 1)[1]
                if sub == "play":
                    lit = d.playing
                elif sub == "cue":
                    lit = d.is_loaded and not d.playing
                elif sub == "sync":
                    lit = d.sync_enabled
                elif sub == "loop_toggle":
                    lit = d.loop_active
                elif sub == "pfl":
                    lit = d.pfl_enabled
                elif sub == "kill_low":
                    lit = d.kill_low
                elif sub.startswith("hot_cue_"):
                    try:
                        idx = int(sub.split("_")[-1]) - 1
                    except ValueError:
                        continue
                    lit = idx in d.hot_cues
            elif action == "fx1.toggle":
                lit = self.mixer.fx1.enabled
            elif action == "fx2.toggle":
                lit = self.mixer.fx2.enabled
            elif action == "ai.toggle_automix":
                lit = self.automix.enabled

            if lit is not None:
                vel = 127 if lit else 0
                key = (b.channel, b.number)
                if self._last_led_state.get(key) != vel:
                    self._last_led_state[key] = vel
                    self.midi_out.send_note(b.channel, b.number, vel)
