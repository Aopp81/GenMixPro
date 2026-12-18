"""Multi-Provider AI DJ Copilot:
- 100% Offline Local DSP Command Engine (zero setup)
- Local Ollama (http://localhost:11434 — auto-detects installed local models + JSON schema output)
- Local / Cloud OpenAI-Compatible (LM Studio, llama.cpp, vLLM, OpenAI, OpenRouter, Groq, DeepSeek)
- Official Google Gemini Interactions API (gemini-4-hydrogen / gemini-4-neon)
"""

from __future__ import annotations

from dataclasses import dataclass
import difflib
import json
import os
import re
import threading
from typing import List, Literal, Optional, Tuple
from pydantic import BaseModel, Field
import requests

from ..models import AutoMixItem, SUPPORTED_AUDIO_EXTS, TrackInfo
from .camelot import order_tracks_for_set


TransitionStyleLit = Literal["smart_auto", "bass_swap", "filter_sweep", "minimal_blend", "echo_out", "drop_cut"]
FXTypeLit = Literal["Echo Delay", "Hall Reverb", "Beat Gater", "Jet Flanger", "Bitcrusher"]
AIProviderType = Literal["offline", "ollama", "gemini", "openai_compat"]

AI_PROVIDER_PRESETS = {
    "offline": ("Offline DSP AI (Built-in)", "", ""),
    "ollama": ("Local AI — Ollama", "http://localhost:11434", "llama3.2"),
    "gemini": ("Google Gemini (Interactions API)", "", "gemini-4-hydrogen"),
    "openai_compat": ("OpenAI-Compatible (LM Studio / OpenAI / OpenRouter)", "http://localhost:1234/v1", "local-model"),
}


@dataclass
class AIProviderConfig:
    provider: str = "offline"   # offline | ollama | gemini | openai_compat
    base_url: str = "http://localhost:11434"
    api_key: str = ""
    model: str = "gemini-4-hydrogen"


class DJPlanTrack(BaseModel):
    filename: str = Field(description="Exact track title or filename from the provided library.")
    transition_style: TransitionStyleLit = Field(
        default="bass_swap",
        description="Transition style used when mixing INTO this track.",
    )
    bars: int = Field(default=16, description="Length of transition in musical bars (4, 8, 16, or 32).")
    fx_type: FXTypeLit = Field(
        default="Echo Delay",
        description="Suggested FX unit for transition polish.",
    )
    dj_note: str = Field(default="", description="Short DJ rationale explaining why this transition works.")


class LiveMixerAction(BaseModel):
    action: Literal[
        "none",
        "start_automix",
        "stop_automix",
        "clear_queue",
        "transition_now",
        "set_bpm",
        "sync_decks",
        "kill_bass",
        "reset_eq",
        "enable_fx",
        "clear_fx",
    ] = Field(default="none", description="Optional immediate mixer control action to execute.")
    target_deck: Literal["A", "B", "BOTH"] = Field(default="A")
    value: Optional[float] = Field(default=None, description="Optional numeric value (e.g., BPM or dry/wet).")
    style: Optional[TransitionStyleLit] = Field(default=None, description="Optional transition style override.")
    bars: Optional[int] = Field(default=None, description="Optional transition length in bars (4, 8, 16, 32).")
    fx_type: Optional[FXTypeLit] = Field(default=None, description="Optional FX type name.")


class DJCopilotResponse(BaseModel):
    reply: str = Field(description="Concise, helpful DJ copilot response for the user.")
    apply_queue: bool = Field(
        default=False,
        description="Set true when returning a new ordered Auto-Mix queue in `set_plan`.",
    )
    set_plan: List[DJPlanTrack] = Field(
        default_factory=list,
        description="Ordered list of tracks & transition settings to load into the Auto-Mix Queue.",
    )
    live_action: LiveMixerAction = Field(
        default_factory=LiveMixerAction,
        description="Immediate action to perform on the live DJ mixer.",
    )


def _extract_json_object(text: str) -> str:
    """Extract JSON payload cleanly even if a local LLM outputs reasoning text or multiple fences."""
    s = (text or "").strip()
    decoder = json.JSONDecoder()
    best_obj: Optional[str] = None

    # First check all markdown fenced blocks, preferring valid JSON matching our schema keys
    for m_fence in re.finditer(r"```(?:json)?\s*(\{.*?\})\s*```", s, flags=re.IGNORECASE | re.DOTALL):
        cand = m_fence.group(1).strip()
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                if "reply" in obj or "live_action" in obj or "set_plan" in obj:
                    return cand
                if best_obj is None:
                    best_obj = cand
        except Exception:
            continue

    idx = 0
    while True:
        brace = s.find("{", idx)
        if brace < 0:
            break
        try:
            obj, end = decoder.raw_decode(s, brace)
            if isinstance(obj, dict):
                cand = s[brace:end]
                if "reply" in obj or "live_action" in obj or "set_plan" in obj:
                    return cand
                if best_obj is None:
                    best_obj = cand
            idx = end
        except Exception:
            idx = brace + 1
    if best_obj is not None:
        return best_obj
    start = s.find("{")
    end = s.rfind("}")
    if start >= 0 and end > start:
        return s[start : end + 1]
    return s


def _validate_copilot_json(raw_text: str) -> DJCopilotResponse:
    """Parse & coerce common local-LLM JSON quirks (nulls, casing, float bars) before Pydantic validation."""
    extracted = _extract_json_object(raw_text)
    data = json.loads(extracted)
    if not isinstance(data, dict):
        raise ValueError("Copilot JSON root must be an object")

    if data.get("reply") is None:
        data["reply"] = ""
    if data.get("apply_queue") is None:
        data["apply_queue"] = False
    if data.get("set_plan") is None:
        data["set_plan"] = []
    if data.get("live_action") is None:
        data["live_action"] = {}

    style_map = {
        "smart_auto": "smart_auto",
        "smart": "smart_auto",
        "smart adaptive": "smart_auto",
        "adaptive": "smart_auto",
        "bass_swap": "bass_swap",
        "bass swap": "bass_swap",
        "filter_sweep": "filter_sweep",
        "filter sweep": "filter_sweep",
        "minimal_blend": "minimal_blend",
        "minimal blend": "minimal_blend",
        "long blend": "minimal_blend",
        "echo_out": "echo_out",
        "echo out": "echo_out",
        "drop_cut": "drop_cut",
        "drop cut": "drop_cut",
    }
    fx_map = {
        "echo delay": "Echo Delay",
        "echo": "Echo Delay",
        "delay": "Echo Delay",
        "hall reverb": "Hall Reverb",
        "reverb": "Hall Reverb",
        "beat gater": "Beat Gater",
        "gater": "Beat Gater",
        "jet flanger": "Jet Flanger",
        "flanger": "Jet Flanger",
        "bitcrusher": "Bitcrusher",
    }

    valid_actions = {
        "none", "start_automix", "stop_automix", "clear_queue", "transition_now",
        "set_bpm", "sync_decks", "kill_bass", "reset_eq", "enable_fx", "clear_fx",
    }
    la = data.get("live_action")
    if isinstance(la, dict):
        if la.get("action") is None:
            la["action"] = "none"
        elif isinstance(la.get("action"), str):
            norm_act = la["action"].strip().lower().replace("-", "_").replace(" ", "_")
            la["action"] = norm_act if norm_act in valid_actions else "none"
        if isinstance(la.get("target_deck"), str):
            la["target_deck"] = la["target_deck"].strip().upper()
            if la["target_deck"] not in ("A", "B", "BOTH"):
                la["target_deck"] = "A"
        if isinstance(la.get("style"), str):
            la["style"] = style_map.get(la["style"].strip().lower().replace("-", "_"), None)
        if isinstance(la.get("fx_type"), str):
            la["fx_type"] = fx_map.get(la["fx_type"].strip().lower(), None)
        if la.get("bars") is not None:
            try:
                la["bars"] = max(2, min(32, int(round(float(la["bars"])))))
            except (TypeError, ValueError):
                la["bars"] = None

    if isinstance(data.get("set_plan"), list):
        for step in data["set_plan"]:
            if not isinstance(step, dict):
                continue
            if step.get("dj_note") is None:
                step["dj_note"] = ""
            if isinstance(step.get("transition_style"), str):
                step["transition_style"] = style_map.get(
                    step["transition_style"].strip().lower().replace("-", "_"), "smart_auto"
                )
            if isinstance(step.get("fx_type"), str):
                step["fx_type"] = fx_map.get(step["fx_type"].strip().lower(), "Echo Delay")
            if step.get("bars") is not None:
                try:
                    step["bars"] = max(4, min(32, int(round(float(step["bars"])))))
                except (TypeError, ValueError):
                    step["bars"] = 16

    return DJCopilotResponse.model_validate(data)


class DJCopilot:
    """Multi-provider AI DJ Copilot supporting Offline DSP, Ollama, Gemini, and OpenAI-compatible APIs."""

    def __init__(self, api_key: Optional[str] = None, config: Optional[AIProviderConfig] = None) -> None:
        env_gemini = os.environ.get("GEMINI_API_KEY", "").strip()
        if config is not None:
            self.config = config
        else:
            key = (api_key if api_key is not None else env_gemini).strip()
            self.config = AIProviderConfig(
                provider="gemini" if key else "offline",
                base_url="http://localhost:11434",
                api_key=key,
                model="gemini-4-hydrogen",
            )
        self._lock = threading.RLock()
        self._last_interaction_id: Optional[str] = None
        self._gemini_client = None
        self._chat_history: List[dict] = []

    @property
    def api_key(self) -> str:
        return self.config.api_key

    @property
    def gemini_available(self) -> bool:
        return self.config.provider == "gemini" and bool(self.config.api_key)

    @property
    def llm_enabled(self) -> bool:
        if self.config.provider == "offline":
            return False
        if self.config.provider == "gemini":
            return bool(self.config.api_key)
        if self.config.provider in ("ollama", "openai_compat"):
            return bool(self.config.base_url.strip()) and bool(self.config.model.strip())
        return False

    def status_label(self) -> str:
        p = self.config.provider
        if p == "ollama" and self.llm_enabled:
            return f"● Local Ollama ({self.config.model})"
        if p == "gemini" and self.llm_enabled:
            return f"● Gemini ({self.config.model})"
        if p == "openai_compat" and self.llm_enabled:
            return f"● OpenAI-Compat ({self.config.model})"
        return "● Offline DSP AI Active (Click 'AI Setup' for Local/Cloud LLM)"

    def set_config(self, cfg: AIProviderConfig) -> None:
        with self._lock:
            self.config = cfg
            self._last_interaction_id = None
            self._gemini_client = None
            self._chat_history.clear()

    def set_api_key(self, key: str) -> None:
        with self._lock:
            self.config.api_key = key.strip()
            if self.config.api_key and self.config.provider == "offline":
                self.config.provider = "gemini"
                self.config.model = "gemini-4-hydrogen"
            elif not self.config.api_key and self.config.provider == "gemini":
                self.config.provider = "offline"
            self._last_interaction_id = None
            self._gemini_client = None

    # ------------------------------------------------------------------
    # Provider Discovery & Connection Test
    # ------------------------------------------------------------------
    @staticmethod
    def fetch_ollama_models(base_url: str = "http://localhost:11434") -> List[str]:
        url = base_url.rstrip("/") + "/api/tags"
        resp = requests.get(url, timeout=2.5)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("name", "")) for m in data.get("models", []) if m.get("name")]

    @staticmethod
    def fetch_openai_models(base_url: str, api_key: str = "") -> List[str]:
        url = base_url.rstrip("/") + "/models"
        headers = {"Authorization": f"Bearer {api_key}"} if api_key.strip() else {}
        resp = requests.get(url, headers=headers, timeout=3.5)
        resp.raise_for_status()
        data = resp.json()
        return [str(m.get("id", "")) for m in data.get("data", []) if m.get("id")]

    def test_connection(self) -> Tuple[bool, str]:
        p = self.config.provider
        if p == "offline":
            return True, "Built-in Offline DSP AI is ready (100% local, zero latency)."
        try:
            if p == "ollama":
                models = self.fetch_ollama_models(self.config.base_url)
                if not models:
                    return True, f"Connected to Ollama at {self.config.base_url}, but no models pulled yet (run `ollama pull llama3.2`)."
                return True, f"Connected to Ollama! Found {len(models)} local model(s): {', '.join(models[:5])}"
            if p == "openai_compat":
                models = self.fetch_openai_models(self.config.base_url, self.config.api_key)
                if models:
                    return True, f"Connected! Available models: {', '.join(models[:5])}"
                return True, f"Endpoint reachable at {self.config.base_url}."
            if p == "gemini":
                if not self.config.api_key:
                    return False, "Enter a Gemini API key first."
                client = self._get_gemini_client()
                inter = client.interactions.create(
                    model=self.config.model or "gemini-4-hydrogen",
                    input="Reply with OK.",
                    store=False,
                    timeout=10.0,
                )
                return True, f"Connected to Gemini ({self.config.model}): {inter.output_text or 'OK'}"
        except Exception as exc:
            return False, f"Connection failed: {exc}"
        return False, "Unknown provider."

    def _get_gemini_client(self):
        with self._lock:
            if self._gemini_client is None:
                from google import genai
                self._gemini_client = genai.Client(
                    api_key=self.config.api_key,
                    http_options={"timeout": 45000},
                )
            return self._gemini_client

    # ------------------------------------------------------------------
    # Unified Prompt Execution
    # ------------------------------------------------------------------
    def _build_context(
        self,
        prompt: str,
        library: List[TrackInfo],
        deck_a_summary: str,
        deck_b_summary: str,
        master_bpm: float,
    ) -> Tuple[str, str]:
        valid_lib = [t for t in library if not t.error]
        shown = valid_lib[:60]
        lib_lines = []
        for t in shown:
            clean_title = re.sub(r"[\r\n\t]+", " ", t.title).strip()
            if t.analysis:
                a = t.analysis
                lib_lines.append(
                    f"- {clean_title} | BPM={a.bpm:.1f} | Key={a.key_name} ({a.camelot}) | "
                    f"Energy={a.energy:.1f}/10 | Dur={a.duration_sec:.0f}s | "
                    f"MixIn={a.mix_in_sec:.1f}s | MixOut={a.mix_out_sec:.1f}s"
                )
            else:
                lib_lines.append(f"- {clean_title} (not yet analyzed)")
        if len(valid_lib) > len(shown):
            lib_lines.append(f"... ({len(valid_lib) - len(shown)} more tracks omitted)")

        system_instruction = (
            "You are GenMix Pro AI, an expert club DJ, harmonic mixing specialist, and live DJ studio "
            "mixer copilot for electronic music (WAV, MP3, M4A, FLAC, etc.). "
            "Inspect the loaded library (BPM, Camelot keys, energy, duration) and deck states, and return ONLY "
            "valid JSON conforming to the requested schema using exact track titles from the library. "
            "Valid transition_style values: smart_auto, bass_swap, filter_sweep, minimal_blend, echo_out, drop_cut. "
            "Valid fx_type values: Echo Delay, Hall Reverb, Beat Gater, Jet Flanger, Bitcrusher. "
            "Valid live_action.action values: none, start_automix, stop_automix, clear_queue, transition_now, "
            "set_bpm, sync_decks, kill_bass, reset_eq, enable_fx, clear_fx. "
            "Prefer harmonic Camelot wheel mixing (+/-1 step or relative A/B), smooth BPM progression, and "
            "bar lengths in {4, 8, 16, 32}. Keep `reply` concise and musical."
        )

        context_prompt = (
            f"Current Master BPM: {master_bpm:.1f}\n"
            f"Deck A: {deck_a_summary}\n"
            f"Deck B: {deck_b_summary}\n"
            f"<library count=\"{len(valid_lib)}\">\n"
            + ("\n".join(lib_lines) if lib_lines else "(empty library)")
            + f"\n</library>\n\n<user_request>\n{prompt}\n</user_request>"
        )
        return system_instruction, context_prompt

    def process_prompt(
        self,
        prompt: str,
        library: List[TrackInfo],
        deck_a_summary: str,
        deck_b_summary: str,
        master_bpm: float,
        active_deck_id: str = "A",
        use_llm: bool = True,
        use_gemini: Optional[bool] = None,
    ) -> DJCopilotResponse:
        # Backwards-compatible alias for `use_gemini` kwarg
        if use_gemini is not None:
            use_llm = use_gemini

        if use_llm and self.llm_enabled:
            p = self.config.provider
            try:
                if p == "gemini":
                    return self._call_gemini(prompt, library, deck_a_summary, deck_b_summary, master_bpm)
                if p == "ollama":
                    return self._call_ollama(prompt, library, deck_a_summary, deck_b_summary, master_bpm)
                if p == "openai_compat":
                    return self._call_openai_compat(prompt, library, deck_a_summary, deck_b_summary, master_bpm)
            except Exception as exc:
                fallback = self._offline_parse(prompt, library, master_bpm, active_deck_id)
                fallback.reply = f"[{p} unavailable: {exc} — handled by local DSP AI]\n{fallback.reply}"
                return fallback
        return self._offline_parse(prompt, library, master_bpm, active_deck_id)

    # ------------------------------------------------------------------
    # Provider 1: Google Gemini Interactions API
    # ------------------------------------------------------------------
    def _call_gemini(
        self,
        prompt: str,
        library: List[TrackInfo],
        deck_a_summary: str,
        deck_b_summary: str,
        master_bpm: float,
    ) -> DJCopilotResponse:
        with self._lock:
            model_name = self.config.model or "gemini-4-hydrogen"
            prev_id = self._last_interaction_id
        client = self._get_gemini_client()
        sys_inst, ctx = self._build_context(prompt, library, deck_a_summary, deck_b_summary, master_bpm)

        base_kwargs = {
            "model": model_name,
            "system_instruction": sys_inst,
            "input": ctx,
            "generation_config": {"thinking_level": "low"},
            "response_format": {
                "type": "text",
                "mime_type": "application/json",
                "schema": DJCopilotResponse.model_json_schema(),
            },
            "timeout": 45.0,
        }
        try:
            kwargs = dict(base_kwargs)
            if prev_id:
                kwargs["previous_interaction_id"] = prev_id
            interaction = client.interactions.create(**kwargs)
        except Exception as exc:
            err_s = str(exc).lower()
            # Only retry without previous_interaction_id if the previous chain ID itself was rejected/expired
            if prev_id and not any(k in err_s for k in ("401", "403", "429", "api key", "quota", "rate")):
                with self._lock:
                    self._last_interaction_id = None
                interaction = client.interactions.create(**base_kwargs)
            else:
                raise

        status = getattr(interaction, "status", "completed")
        out_text = getattr(interaction, "output_text", None)
        if status != "completed" or not out_text:
            with self._lock:
                self._last_interaction_id = None
            raise RuntimeError(f"Gemini interaction incomplete (status={status})")

        parsed = _validate_copilot_json(out_text)
        with self._lock:
            self._last_interaction_id = getattr(interaction, "id", None)
        return parsed

    # ------------------------------------------------------------------
    # Provider 2: Local Ollama (/api/chat with native JSON Schema!)
    # ------------------------------------------------------------------
    def _call_ollama(
        self,
        prompt: str,
        library: List[TrackInfo],
        deck_a_summary: str,
        deck_b_summary: str,
        master_bpm: float,
    ) -> DJCopilotResponse:
        with self._lock:
            base_url = self.config.base_url
            model_name = self.config.model
            history_tail = list(self._chat_history[-6:])
        sys_inst, ctx = self._build_context(prompt, library, deck_a_summary, deck_b_summary, master_bpm)
        url = base_url.rstrip("/") + "/api/chat"

        messages = [{"role": "system", "content": sys_inst}]
        messages.extend(history_tail)
        messages.append({"role": "user", "content": ctx})

        payload = {
            "model": model_name,
            "messages": messages,
            "stream": False,
            "format": DJCopilotResponse.model_json_schema(),
            "options": {"temperature": 0.3},
        }
        resp = requests.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        raw_content = ((resp.json().get("message") or {}).get("content") or "")
        parsed = _validate_copilot_json(raw_content)

        with self._lock:
            self._chat_history.append({"role": "user", "content": prompt})
            self._chat_history.append({"role": "assistant", "content": parsed.model_dump_json()})
            if len(self._chat_history) > 12:
                self._chat_history = self._chat_history[-12:]
        return parsed

    # ------------------------------------------------------------------
    # Provider 3: OpenAI-Compatible (LM Studio, llama.cpp, OpenAI, OpenRouter, Groq)
    # ------------------------------------------------------------------
    def _call_openai_compat(
        self,
        prompt: str,
        library: List[TrackInfo],
        deck_a_summary: str,
        deck_b_summary: str,
        master_bpm: float,
    ) -> DJCopilotResponse:
        with self._lock:
            base_url = self.config.base_url
            model_name = self.config.model
            api_key = self.config.api_key
            history_tail = list(self._chat_history[-6:])
        sys_inst, ctx = self._build_context(prompt, library, deck_a_summary, deck_b_summary, master_bpm)
        schema_str = json.dumps(DJCopilotResponse.model_json_schema())
        full_sys = f"{sys_inst}\n\nReturn ONLY a JSON object matching this JSON schema:\n{schema_str}"

        url = base_url.rstrip("/") + "/chat/completions"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        messages = [{"role": "system", "content": full_sys}]
        messages.extend(history_tail)
        messages.append({"role": "user", "content": ctx})

        payload = {
            "model": model_name,
            "messages": messages,
            "temperature": 0.3,
            "response_format": {"type": "json_object"},
        }
        resp = requests.post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code in (400, 422):
            # Some local OpenAI-compat servers reject response_format; retry cleanly without it
            payload.pop("response_format", None)
            resp = requests.post(url, headers=headers, json=payload, timeout=60)
        resp.raise_for_status()

        choices = resp.json().get("choices") or []
        raw_content = (((choices[0] or {}).get("message") or {}).get("content") or "") if choices else ""
        parsed = _validate_copilot_json(raw_content)

        with self._lock:
            self._chat_history.append({"role": "user", "content": prompt})
            self._chat_history.append({"role": "assistant", "content": parsed.model_dump_json()})
            if len(self._chat_history) > 12:
                self._chat_history = self._chat_history[-12:]
        return parsed

    # ------------------------------------------------------------------
    # Built-in 100% Offline Natural-Language DJ Parser
    # ------------------------------------------------------------------
    def _offline_parse(
        self,
        prompt: str,
        library: List[TrackInfo],
        master_bpm: float,
        active_deck_id: str = "A",
    ) -> DJCopilotResponse:
        p = prompt.lower().strip()

        has_a = bool(re.search(r"\bdeck\s*a\b|\bon\s+a\b|\band\s+a\b", p))
        has_b = bool(re.search(r"\bdeck\s*b\b|\bon\s+b\b|\band\s+b\b", p))
        if "both" in p or (has_a and has_b):
            target: Literal["A", "B", "BOTH"] = "BOTH"
        elif has_b:
            target = "B"
        elif has_a:
            target = "A"
        else:
            target = "B" if active_deck_id.upper() == "B" else "A"

        style: Optional[TransitionStyleLit] = None
        if re.search(r"\b(smart|adaptive|landscape)\b", p):
            style = "smart_auto"
        elif re.search(r"\b(filter\s*sweep|sweep)\b", p):
            style = "filter_sweep"
        elif re.search(r"\becho\s*out\b", p):
            style = "echo_out"
        elif re.search(r"\b(minimal\s*blend|long\s*blend|hypnotic\s*blend)\b", p):
            style = "minimal_blend"
        elif re.search(r"\b(drop\s*cut|slam\s*cut|quick\s*cut)\b", p):
            style = "drop_cut"
        elif re.search(r"\b(bass\s*swap|club\s*swap)\b", p):
            style = "bass_swap"

        bars: Optional[int] = None
        m_bars = re.search(r"\b(\d{1,2})\s*[-]?\s*bar", p)
        if m_bars:
            raw_b = int(m_bars.group(1))
            bars = min([4, 8, 16, 32], key=lambda x: abs(x - raw_b))

        # 1. Queue clear
        if re.search(r"\b(clear|empty|wipe|reset)\s+(the\s+)?(ai\s+)?queue\b", p):
            return DJCopilotResponse(
                reply="Cleared the Auto-Mix Queue.",
                live_action=LiveMixerAction(action="clear_queue"),
            )

        # 2. Stop Auto-Mix (avoid matching "off-beat set" or "don't stop")
        negated_stop = bool(re.search(r"\b(don'?t|do\s+not|never)\s+stop\b", p))
        if not negated_stop and (
            re.search(r"\b(stop|pause|disable|turn\s+off)\s+(the\s+|playing\s+)?(a\s+)?(auto[\s-]?mix|dj\s+set|set)\b", p)
            or re.search(r"\b(manual|take\s*over|automix\s*off|auto[\s-]?mix\s+off)\b", p)
        ):
            return DJCopilotResponse(
                reply="AI Auto-Mix disengaged — full manual deck control restored.",
                live_action=LiveMixerAction(action="stop_automix"),
            )

        # 3. Direct EQ / Bass Kill / FX Disable (evaluated BEFORE generic style+now or enable_fx!)
        if re.search(r"\b(kill|cut|drop)\s+(the\s+)?(bass|lows?)\b|\blow\s+kill\b", p):
            return DJCopilotResponse(
                reply=f"Toggling Low EQ Bass Kill on Deck {target}.",
                live_action=LiveMixerAction(action="kill_bass", target_deck=target),
            )

        if re.search(r"\b(reset|flat|clear)\s+(the\s+)?eq\b", p):
            eq_tgt: Literal["A", "B", "BOTH"] = target if (has_a or has_b) else "BOTH"
            return DJCopilotResponse(
                reply=f"Resetting EQ and Filters to flat unity on Deck {eq_tgt}.",
                live_action=LiveMixerAction(action="reset_eq", target_deck=eq_tgt),
            )

        if re.search(
            r"\b(clear|stop|disable|turn\s+off|kill)\s+(the\s+)?(fx|effects?|reverb|echo|delay|gater?|flang(?:er)?|bit?crush(?:er)?)\b"
            r"|\b(fx|reverb|echo|delay|gater?|flang(?:er)?|bit?crush(?:er)?)\s+off\b",
            p,
        ):
            fx_tgt: Literal["A", "B", "BOTH"] = target if (has_a or has_b) else "BOTH"
            return DJCopilotResponse(
                reply=f"Disabling FX on Deck {fx_tgt}.",
                live_action=LiveMixerAction(action="clear_fx", target_deck=fx_tgt),
            )

        # 4. Set BPM
        m_bpm = re.search(
            r"(?:\b(?:bpm|tempo)\s*(?:to|=)?\s*(\d{2,3}(?:\.\d+)?)\b|\b(\d{2,3}(?:\.\d+)?)\s*bpm\b)",
            p,
        )
        if m_bpm:
            raw = m_bpm.group(1) or m_bpm.group(2)
            tgt = max(75.0, min(175.0, float(raw)))
            return DJCopilotResponse(
                reply=f"Setting master tempo to {tgt:.1f} BPM and syncing decks.",
                live_action=LiveMixerAction(action="set_bpm", value=tgt),
            )

        # 5. Build / plan a harmonic DJ set (skip immediate live-transition phrases like "make a bass swap mix now"!)
        is_immediate_mix = bool(
            any(w in p for w in ("mix now", "transition now", "next track", "crossfade now", "blend now"))
            or (style is not None and re.search(r"\bnow\b", p))
        )
        if (not is_immediate_mix) and re.search(
            r"\b(?:build|plan|make|create|order|sort)\b.*\b(?:set|queue|playlist|journey|mix|arc)\b"
            r"|\b(?:harmonic|minimal|energy|ascending|peak|dj)\s+(?:set|playlist|queue|journey|arc)\b",
            p,
        ):
            valid_lib = [t for t in library if not t.error]
            if not valid_lib:
                return DJCopilotResponse(
                    reply="Your library is empty! Drag in WAV/MP3/M4A files or click 'Generate WAVs…' first."
                )
            if "peak" in p or "journey" in p or "arc" in p or "cooldown" in p:
                arc = "peak_arc"
                arc_label = "Warm-Up → Peak → Cooldown Arc"
            elif "ascend" in p or "build up" in p or "rising" in p or "energy" in p:
                arc = "ascending"
                arc_label = "Ascending Energy Build"
            else:
                arc = "minimal_flow"
                arc_label = "Harmonic Minimal Flow"

            ordered = order_tracks_for_set(valid_lib, arc=arc)
            chosen_style = style or ("minimal_blend" if arc == "minimal_flow" else "bass_swap")
            chosen_bars = bars or 16

            plan_items: List[DJPlanTrack] = []
            for idx, trk in enumerate(ordered):
                an = trk.analysis
                item_style: TransitionStyleLit = chosen_style
                if style is None and idx > 0 and an:
                    if an.energy >= 7.5:
                        item_style = "bass_swap"
                    elif idx == len(ordered) - 1:
                        item_style = "echo_out"
                    elif idx % 2 == 0:
                        item_style = "filter_sweep"
                note = (
                    f"{an.bpm:.0f} BPM · {an.camelot} ({an.key_name}) · E{an.energy:.1f}"
                    if an
                    else "Ready to mix"
                )
                plan_items.append(
                    DJPlanTrack(
                        filename=trk.title,
                        transition_style=item_style,
                        bars=chosen_bars,
                        fx_type="Echo Delay" if item_style == "echo_out" else "Hall Reverb",
                        dj_note=note,
                    )
                )

            negated_start = bool(re.search(r"\b(don'?t|do\s+not|without|no)\s+start\b", p))
            should_start = (not negated_start) and bool(
                re.search(r"\b(and\s+start|and\s+play|start\s+it|start\s+auto[\s-]?mix|go\s+live)\b", p)
            )
            return DJCopilotResponse(
                reply=(
                    f"Built a {len(plan_items)}-track {arc_label} set ordered by Camelot key & BPM. "
                    + ("Starting AI Auto-Mix!" if should_start else "Loaded into Auto-Mix Queue — press AUTO-MIX to start.")
                ),
                apply_queue=True,
                set_plan=plan_items,
                live_action=LiveMixerAction(action="start_automix" if should_start else "none"),
            )

        # 6. Immediate transition trigger (preserve default/queue style & bars when not explicitly specified!)
        if is_immediate_mix:
            chosen_bars = bars if bars is not None else (4 if style == "drop_cut" else None)
            st_lbl = style.replace("_", " ") if style else "smart/queued"
            b_lbl = f" ({chosen_bars} bars)" if chosen_bars else ""
            return DJCopilotResponse(
                reply=f"Triggering live {st_lbl} transition{b_lbl} now!",
                live_action=LiveMixerAction(
                    action="transition_now",
                    style=style,
                    bars=chosen_bars,
                ),
            )

        # 7. Start Auto-Mix
        negated_automix = bool(re.search(r"\b(don'?t|do\s+not|never|no)\s+(start|enable|engage|run|turn)\b", p))
        if (not negated_automix) and (
            re.search(r"\b(start|enable|engage|run)\s+(the\s+)?auto[\s-]?mix\b", p)
            or re.search(r"\bauto[\s-]?mix\s+on\b", p)
        ):
            return DJCopilotResponse(
                reply="Engaging AI Auto-Mix! Watching beatgrid and mix-out phrase.",
                live_action=LiveMixerAction(action="start_automix", style=style, bars=bars),
            )

        # 8. Beat-Sync
        if re.search(r"\b(sync|beatmatch)\b", p):
            return DJCopilotResponse(
                reply="Beat-syncing & phase-aligning slave deck to Master.",
                live_action=LiveMixerAction(action="sync_decks"),
            )

        # 9. Enable FX (strict word-boundary + negation guard; never misfire on "echo out" or "no reverb"!)
        negated_fx = bool(
            re.search(r"\b(no|without|don'?t|do\s+not|skip|avoid)\s+(?:the\s+)?(?:fx|reverb|echo|delay|gater?|flang\w*|crush\w*)\b", p)
        )
        if not negated_fx:
            for fx_pat, fx_name in [
                (r"\breverb\b", "Hall Reverb"),
                (r"\b(beat\s*)?gater?\b", "Beat Gater"),
                (r"\bflang(e|er|ing)?\b", "Jet Flanger"),
                (r"\b(bit\s*)?crush(er)?\b", "Bitcrusher"),
                (r"\becho\b", "Echo Delay"),
                (r"\bdelay\b", "Echo Delay"),
            ]:
                if fx_pat == r"\becho\b" and style == "echo_out":
                    continue
                if re.search(fx_pat, p):
                    return DJCopilotResponse(
                        reply=f"Engaging {fx_name} on Deck {target}.",
                        live_action=LiveMixerAction(
                            action="enable_fx",
                            target_deck=target,
                            fx_type=fx_name,  # type: ignore[arg-type]
                            value=0.45,
                        ),
                    )

        # 10. Standalone transition style request (e.g. "echo out", "do a filter sweep", "bass swap 8 bars")
        negated_style = bool(re.search(r"\b(don'?t|do\s+not|never|no|without|avoid)\b", p)) or p.endswith("?")
        if style is not None and not negated_style:
            chosen_bars = bars if bars is not None else (4 if style == "drop_cut" else None)
            st_lbl = style.replace("_", " ")
            b_lbl = f" ({chosen_bars} bars)" if chosen_bars else ""
            return DJCopilotResponse(
                reply=f"Triggering live {st_lbl} transition{b_lbl} now!",
                live_action=LiveMixerAction(
                    action="transition_now",
                    style=style,
                    bars=chosen_bars,
                ),
            )

        return DJCopilotResponse(
            reply=(
                "Try commands like:\n"
                "• 'Build a harmonic minimal set and start'\n"
                "• 'Filter sweep now' or 'Mix now with 16 bar bass swap'\n"
                "• 'Set 126 bpm', 'Kill bass deck A', 'Echo on deck B', or 'Clear queue'\n"
                "(Click 'AI Setup' to connect Local Ollama, LM Studio, Gemini, or OpenAI-compatible models!)"
            )
        )


def _strip_audio_ext(name: str) -> str:
    low = name.strip().lower()
    for ext in SUPPORTED_AUDIO_EXTS:
        if low.endswith(ext):
            return low[: -len(ext)].strip()
    return low


def resolve_plan_to_queue(
    plan: List[DJPlanTrack],
    library: List[TrackInfo],
) -> Tuple[List[AutoMixItem], List[str]]:
    """Match AI-planned track titles safely to library paths; returns (resolved_items, unmatched_names)."""
    valid_lib = [t for t in library if not t.error]
    by_title = {t.title.strip().lower(): t for t in valid_lib}
    by_base = {os.path.basename(t.path).strip().lower(): t for t in valid_lib}

    items: List[AutoMixItem] = []
    unmatched: List[str] = []
    matched_paths: set[str] = set()

    def _trailing_num(s: str) -> Optional[str]:
        m = re.search(r"(\d+)$", s.strip())
        return m.group(1) if m else None

    for step in plan:
        raw = step.filename.strip()
        if not raw:
            continue
        # Strip LLM formatting artifacts: list bullets ("- ", "1. "), copied "| BPM=..." metadata, or folder paths
        cleaned = re.sub(r"^(?:[-*•]\s+|\d+[.)]\s+)", "", raw).strip()
        if " | " in cleaned:
            cleaned = cleaned.split(" | ", 1)[0].strip()
        base_clean = os.path.basename(cleaned) if ("/" in cleaned or "\\" in cleaned) else cleaned

        key_full = base_clean.lower()
        key_clean = _strip_audio_ext(base_clean)
        if not key_clean:
            unmatched.append(raw)
            continue

        match = by_title.get(key_clean) or by_title.get(key_full) or by_base.get(key_full)
        if match is None:
            best_t = None
            best_ratio = 0.0
            req_num = _trailing_num(key_clean)
            for t in valid_lib:
                np_t = os.path.normcase(os.path.abspath(t.path))
                if np_t in matched_paths:
                    continue
                t_low = t.title.strip().lower()
                cand_num = _trailing_num(t_low)
                if req_num is not None and cand_num is not None and req_num != cand_num:
                    continue
                r = difflib.SequenceMatcher(None, key_clean, t_low).ratio()
                if r > best_ratio:
                    best_ratio = r
                    best_t = t
            if best_t is not None and best_ratio >= 0.72:
                match = best_t

        if match is not None:
            matched_paths.add(os.path.normcase(os.path.abspath(match.path)))
            bars = min([4, 8, 16, 32], key=lambda x: abs(x - int(step.bars)))
            items.append(
                AutoMixItem(
                    track_path=match.path,
                    title=match.title,
                    style=step.transition_style,
                    bars=bars,
                    fx_type=step.fx_type,
                    notes=step.dj_note,
                )
            )
        else:
            unmatched.append(raw)

    return items, unmatched
