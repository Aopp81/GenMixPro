"""AI Auto-Mix Queue (reorderable, drag-accepting, non-destructive) & Multi-Provider AI DJ Copilot Panel."""

from __future__ import annotations

import os
from typing import List, Optional
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter
from PyQt6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QListWidget,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from ..ai.copilot import AI_PROVIDER_PRESETS, AIProviderConfig, DJCopilot
from ..audio.audio_io import is_supported_audio
from ..models import AutoMixItem, TRANSITION_STYLES


class _AIProbeWorker(QThread):
    """Non-blocking background worker for AI provider model detection & connection testing."""

    modelsReady = pyqtSignal(list, str)   # (models, error_msg)
    testFinished = pyqtSignal(bool, str)  # (ok, message)

    def __init__(self, mode: str, cfg: AIProviderConfig) -> None:
        super().__init__()
        self.mode = mode
        self.cfg = cfg

    def run(self) -> None:
        if self.mode == "detect":
            try:
                if self.cfg.provider == "ollama":
                    models = DJCopilot.fetch_ollama_models(self.cfg.base_url or "http://localhost:11434")
                elif self.cfg.provider == "openai_compat":
                    models = DJCopilot.fetch_openai_models(self.cfg.base_url, self.cfg.api_key)
                else:
                    models = []
                self.modelsReady.emit(models, "")
            except Exception as exc:
                self.modelsReady.emit([], str(exc))
        else:
            try:
                ok, msg = DJCopilot(config=self.cfg).test_connection()
                self.testFinished.emit(ok, msg)
            except Exception as exc:
                self.testFinished.emit(False, f"Connection failed: {exc}")


_ORPHANED_AI_PROBES: List[QThread] = []


def _cleanup_orphaned_probe(w: QThread) -> None:
    if w in _ORPHANED_AI_PROBES:
        _ORPHANED_AI_PROBES.remove(w)
    w.deleteLater()


class AISettingsDialog(QDialog):
    """Multi-Provider AI Configuration Dialog (Offline DSP, Local Ollama, Gemini, LM Studio / OpenAI / OpenRouter)."""

    def __init__(self, current_cfg: AIProviderConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle("AI DJ Copilot — Provider Setup (Local & Cloud)")
        self.setMinimumWidth(460)
        self._cfg = AIProviderConfig(
            provider=current_cfg.provider,
            base_url=current_cfg.base_url,
            api_key=current_cfg.api_key,
            model=current_cfg.model,
        )
        self._probe_workers: List[_AIProbeWorker] = []
        self._detect_seq: int = 0
        self._test_seq: int = 0
        self._build_ui()
        self._load_into_fields()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        info = QLabel(
            "Choose how the AI DJ Copilot plans sets & executes natural-language commands.\n"
            "Local DSP AI always works offline as an instant fallback."
        )
        info.setStyleSheet("color: #A3B3C9; font-size: 11px;")
        info.setWordWrap(True)
        lay.addWidget(info)

        form = QFormLayout()
        form.setSpacing(8)

        self.provider_combo = QComboBox()
        for key, (label, _url, _mod) in AI_PROVIDER_PRESETS.items():
            self.provider_combo.addItem(label, key)
        self.provider_combo.currentIndexChanged.connect(self._on_provider_changed)
        form.addRow("AI Provider:", self.provider_combo)

        # Quick Endpoint Presets row (visible for OpenAI-Compatible)
        self.preset_row_widget = QWidget()
        pr_lay = QHBoxLayout(self.preset_row_widget)
        pr_lay.setContentsMargins(0, 0, 0, 0)
        pr_lay.setSpacing(4)
        for lbl, url, mod in [
            ("LM Studio", "http://localhost:1234/v1", "local-model"),
            ("llama.cpp", "http://localhost:8080/v1", "local-model"),
            ("OpenAI", "https://api.openai.com/v1", "gpt-4o-mini"),
            ("OpenRouter", "https://openrouter.ai/api/v1", "anthropic/claude-3.5-sonnet"),
            ("Groq", "https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
        ]:
            b = QPushButton(lbl)
            b.setStyleSheet("font-size: 10px; padding: 2px 6px;")
            b.clicked.connect(lambda _c, u=url, m=mod: self._apply_compat_preset(u, m))
            pr_lay.addWidget(b)
        form.addRow("Presets:", self.preset_row_widget)

        self.url_edit = QLineEdit()
        self.url_edit.setPlaceholderText("http://localhost:11434")
        form.addRow("Endpoint URL:", self.url_edit)

        mod_row = QHBoxLayout()
        mod_row.setSpacing(4)
        self.model_combo = QComboBox()
        self.model_combo.setEditable(True)
        mod_row.addWidget(self.model_combo, 1)
        self.detect_btn = QPushButton("Detect Models")
        self.detect_btn.clicked.connect(self._on_detect_models)
        mod_row.addWidget(self.detect_btn)
        form.addRow("Model:", mod_row)

        self.key_edit = QLineEdit()
        self.key_edit.setEchoMode(QLineEdit.EchoMode.Password)
        self.key_edit.setPlaceholderText("Optional for local Ollama / LM Studio")
        form.addRow("API Key:", self.key_edit)

        lay.addLayout(form)

        test_row = QHBoxLayout()
        self.test_btn = QPushButton("Test Connection")
        self.test_btn.clicked.connect(self._on_test)
        test_row.addWidget(self.test_btn)

        self.status_lbl = QLabel("")
        self.status_lbl.setWordWrap(True)
        self.status_lbl.setStyleSheet("font-size: 11px; color: #A3B3C9;")
        test_row.addWidget(self.status_lbl, 1)
        lay.addLayout(test_row)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay.addWidget(buttons)

    def _load_into_fields(self) -> None:
        idx = self.provider_combo.findData(self._cfg.provider)
        if idx >= 0:
            self.provider_combo.blockSignals(True)
            self.provider_combo.setCurrentIndex(idx)
            self.provider_combo.blockSignals(False)
        self.url_edit.setText(self._cfg.base_url)
        self.key_edit.setText(self._cfg.api_key)
        self._update_field_visibility(self._cfg.provider)
        self.model_combo.setCurrentText(self._cfg.model)

    def _update_field_visibility(self, prov: str) -> None:
        self.preset_row_widget.setVisible(prov == "openai_compat")
        self.url_edit.setEnabled(prov in ("ollama", "openai_compat"))
        self.model_combo.setEnabled(prov != "offline")
        self.detect_btn.setEnabled(prov in ("ollama", "openai_compat"))
        self.key_edit.setEnabled(prov in ("gemini", "openai_compat"))

        self.model_combo.clear()
        if prov == "gemini":
            self.model_combo.addItems(["gemini-4-hydrogen", "gemini-4-neon", "gemini-3.5-flash-lite"])
        elif prov == "ollama":
            self.model_combo.addItems(["llama3.2", "qwen2.5:7b", "mistral", "gemma3"])
        elif prov == "openai_compat":
            self.model_combo.addItems(["local-model", "gpt-4o-mini", "llama-3.3-70b-versatile"])

    def _on_provider_changed(self) -> None:
        self._detect_seq += 1
        self._test_seq += 1
        prov = str(self.provider_combo.currentData() or "offline")
        _lbl, def_url, def_mod = AI_PROVIDER_PRESETS[prov]
        self._update_field_visibility(prov)
        if def_url:
            self.url_edit.setText(def_url)
        if def_mod:
            self.model_combo.setCurrentText(def_mod)
        if prov == "ollama":
            self._on_detect_models()

    def _apply_compat_preset(self, url: str, model: str) -> None:
        self.url_edit.setText(url)
        self.model_combo.setCurrentText(model)

    def _retire_probe(self, w: _AIProbeWorker) -> None:
        if w in self._probe_workers:
            self._probe_workers.remove(w)
        w.deleteLater()

    def _on_detect_models(self) -> None:
        cfg = self.get_config()
        if cfg.provider not in ("ollama", "openai_compat"):
            return
        self._detect_seq += 1
        seq = self._detect_seq
        prov_at_start = cfg.provider
        self.detect_btn.setEnabled(False)
        self.status_lbl.setText("Detecting models…")
        self.status_lbl.setStyleSheet("font-size: 11px; color: #00D4FF;")
        w = _AIProbeWorker("detect", cfg)
        w.modelsReady.connect(lambda m, e, s=seq, p=prov_at_start: self._on_models_ready(m, e, s, p))
        w.finished.connect(lambda worker=w: self._retire_probe(worker))
        self._probe_workers.append(w)
        w.start()

    def _on_models_ready(self, models: list, err: str, seq: int, prov_at_start: str) -> None:
        prov = str(self.provider_combo.currentData() or "offline")
        if seq != self._detect_seq or prov != prov_at_start:
            return
        self.detect_btn.setEnabled(prov in ("ollama", "openai_compat"))
        if err:
            self.status_lbl.setText(f"Could not detect models: {err}")
            self.status_lbl.setStyleSheet("font-size: 11px; color: #FF6B81;")
            return
        if models:
            cur = self.model_combo.currentText().strip()
            self.model_combo.clear()
            self.model_combo.addItems(models)
            if cur in models:
                self.model_combo.setCurrentText(cur)
            self.status_lbl.setText(f"Detected {len(models)} model(s)!")
            self.status_lbl.setStyleSheet("font-size: 11px; color: #00E676;")
        else:
            self.status_lbl.setText("Server reachable, but no models found.")
            self.status_lbl.setStyleSheet("font-size: 11px; color: #FFEA00;")

    def _on_test(self) -> None:
        self._test_seq += 1
        seq = self._test_seq
        self.test_btn.setEnabled(False)
        self.status_lbl.setText("Testing connection…")
        self.status_lbl.setStyleSheet("font-size: 11px; color: #00D4FF;")
        w = _AIProbeWorker("test", self.get_config())
        w.testFinished.connect(lambda ok, msg, s=seq: self._on_test_finished(ok, msg, s))
        w.finished.connect(lambda worker=w: self._retire_probe(worker))
        self._probe_workers.append(w)
        w.start()

    def _on_test_finished(self, ok: bool, msg: str, seq: int) -> None:
        self.test_btn.setEnabled(True)
        if seq != self._test_seq:
            return
        self.status_lbl.setText(msg)
        self.status_lbl.setStyleSheet(f"font-size: 11px; color: {'#00E676' if ok else '#FF6B81'};")

    def done(self, result: int) -> None:
        for w in list(self._probe_workers):
            if w.isRunning() and not w.wait(1500):
                for sig in (w.modelsReady, w.testFinished, w.finished):
                    try:
                        sig.disconnect()
                    except Exception:
                        pass
                if w in self._probe_workers:
                    self._probe_workers.remove(w)
                _ORPHANED_AI_PROBES.append(w)
                w.finished.connect(lambda worker=w: _cleanup_orphaned_probe(worker))
                if not w.isRunning():
                    _cleanup_orphaned_probe(w)
        super().done(result)

    def get_config(self) -> AIProviderConfig:
        return AIProviderConfig(
            provider=str(self.provider_combo.currentData() or "offline"),
            base_url=self.url_edit.text().strip(),
            api_key=self.key_edit.text().strip(),
            model=self.model_combo.currentText().strip(),
        )


class _QueueListWidget(QListWidget):
    """Queue list accepting audio drops from Library, Delete-key removal, and empty-state guidance."""

    filesDropped = pyqtSignal(list)
    deletePressed = pyqtSignal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setAcceptDrops(True)

    def dragEnterEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            event.acceptProposedAction()
        else:
            super().dragMoveEvent(event)

    def dropEvent(self, event) -> None:
        if event.mimeData().hasUrls():
            paths = []
            for url in event.mimeData().urls():
                p = url.toLocalFile()
                if p and os.path.isfile(p) and is_supported_audio(p):
                    paths.append(p)
            if paths:
                self.filesDropped.emit(paths)
            event.acceptProposedAction()
            return
        super().dropEvent(event)

    def keyPressEvent(self, event) -> None:
        if event.key() in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            row = self.currentRow()
            if row >= 0:
                self.deletePressed.emit(row)
                event.accept()
                return
        super().keyPressEvent(event)

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if self.count() == 0:
            p = QPainter(self.viewport())
            p.setPen(QColor("#8B9BB4"))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(
                self.viewport().rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Queue empty — click a preset above or drag tracks here",
            )


class AIPanel(QFrame):
    """AI Auto-Mix Controls, Reorderable Transition Queue, and Multi-Provider AI DJ Copilot."""

    toggleAutoMixRequested = pyqtSignal(bool)
    mixNowRequested = pyqtSignal(str, int)
    buildSetRequested = pyqtSignal(str)
    clearQueueRequested = pyqtSignal()
    removeQueueIndexRequested = pyqtSignal(int)
    moveQueueItemRequested = pyqtSignal(int, int)
    editQueueItemRequested = pyqtSignal(int, str, int)
    filesDroppedToQueue = pyqtSignal(list)
    styleDefaultsChanged = pyqtSignal(str, int)
    loopQueueToggled = pyqtSignal(bool)
    promptSubmitted = pyqtSignal(str, bool)
    aiConfigUpdated = pyqtSignal(object)  # AIProviderConfig

    def __init__(self, initial_cfg: AIProviderConfig, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("BottomCard")
        self._cfg = initial_cfg
        self._busy = False
        self._queue_snapshot: List[AutoMixItem] = []
        self._last_prog_text = ""
        self._last_prog_val = -1
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(10, 7, 10, 7)
        lay.setSpacing(5)

        top = QHBoxLayout()
        top.setSpacing(5)

        hdr = QLabel("AI AUTO-MIX & DJ COPILOT")
        hdr.setObjectName("SectionTitle")
        top.addWidget(hdr)

        top.addStretch(1)

        self.automix_btn = QPushButton("⚡ AUTO-MIX")
        self.automix_btn.setObjectName("AutoMixBtn")
        self.automix_btn.setCheckable(True)
        self.automix_btn.setToolTip("Engage continuous AI beat-matched Auto-Mix (channel fader transitions)")
        self.automix_btn.clicked.connect(self.toggleAutoMixRequested.emit)
        top.addWidget(self.automix_btn)

        self.mix_now_btn = QPushButton("MIX NOW →")
        self.mix_now_btn.setObjectName("MixNowBtn")
        self.mix_now_btn.setToolTip("Trigger immediate beat-matched transition (Ctrl+M)")
        self.mix_now_btn.clicked.connect(self._on_mix_now)
        top.addWidget(self.mix_now_btn)

        self.style_combo = QComboBox()
        for key, label in TRANSITION_STYLES:
            self.style_combo.addItem(label, key)
        self.style_combo.setToolTip("Default AI transition style")
        self.style_combo.currentIndexChanged.connect(self._emit_defaults)
        top.addWidget(self.style_combo)

        self.bars_combo = QComboBox()
        for b in [4, 8, 16, 32]:
            self.bars_combo.addItem(f"{b} Bars", b)
        self.bars_combo.setCurrentIndex(2)
        self.bars_combo.setToolTip("Default AI transition length in bars")
        self.bars_combo.currentIndexChanged.connect(self._emit_defaults)
        top.addWidget(self.bars_combo)

        self.loop_chk = QCheckBox("Loop")
        self.loop_chk.setChecked(True)
        self.loop_chk.setToolTip("Rotate completed tracks back to the end of the Auto-Mix Queue")
        self.loop_chk.toggled.connect(self.loopQueueToggled.emit)
        top.addWidget(self.loop_chk)
        lay.addLayout(top)

        row2 = QHBoxLayout()
        row2.setSpacing(4)
        for label, arc, tip in [
            ("Harmonic Minimal", "minimal_flow", "Sort library for smoothest Camelot key & BPM transitions"),
            ("Ascending Energy", "ascending", "Build progressively from deepest groove to peak energy"),
            ("Peak Arc", "peak_arc", "Warm-up → Peak at 70% → Smooth cooldown"),
        ]:
            btn = QPushButton(label)
            btn.setToolTip(tip)
            btn.setStyleSheet("font-size: 11px; padding: 3px 7px;")
            btn.clicked.connect(lambda _c, a=arc: self.buildSetRequested.emit(a))
            row2.addWidget(btn)

        clear_btn = QPushButton("Clear Q")
        clear_btn.setStyleSheet("font-size: 11px; padding: 3px 7px;")
        clear_btn.clicked.connect(self.clearQueueRequested.emit)
        row2.addWidget(clear_btn)
        row2.addStretch(1)
        lay.addLayout(row2)

        self.progress = QProgressBar()
        self.progress.setRange(0, 100)
        self.progress.setValue(0)
        self.progress.setTextVisible(True)
        self.progress.setFormat("Idle — ready for Auto-Mix")
        self.progress.setFixedHeight(16)
        self.progress.setStyleSheet(
            "QProgressBar { background: #0E1118; border: 1px solid #252E40; border-radius: 4px; "
            "text-align: center; font-size: 10px; color: #CBD5E1; }"
            "QProgressBar::chunk { background: #7C4DFF; border-radius: 3px; }"
        )
        lay.addWidget(self.progress)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)

        q_widget = QWidget()
        q_lay = QVBoxLayout(q_widget)
        q_lay.setContentsMargins(0, 0, 4, 0)
        q_lay.setSpacing(3)

        q_bar = QHBoxLayout()
        q_bar.setSpacing(3)
        q_hdr = QLabel("AUTO-MIX QUEUE")
        q_hdr.setStyleSheet("color: #8B9BB4; font-size: 10px; font-weight: 700;")
        q_bar.addWidget(q_hdr)
        q_bar.addStretch(1)

        btn_up = QPushButton("▲")
        btn_up.setFixedSize(22, 18)
        btn_up.setStyleSheet("font-size: 9px; padding: 0px;")
        btn_up.setToolTip("Move selected track up in queue")
        btn_up.clicked.connect(lambda: self._move_selected(-1))
        q_bar.addWidget(btn_up)

        btn_dn = QPushButton("▼")
        btn_dn.setFixedSize(22, 18)
        btn_dn.setStyleSheet("font-size: 9px; padding: 0px;")
        btn_dn.setToolTip("Move selected track down in queue")
        btn_dn.clicked.connect(lambda: self._move_selected(1))
        q_bar.addWidget(btn_dn)

        btn_del = QPushButton("✕")
        btn_del.setFixedSize(22, 18)
        btn_del.setStyleSheet("font-size: 9px; padding: 0px; color: #FF6B81;")
        btn_del.setToolTip("Remove selected track from queue (Delete)")
        btn_del.clicked.connect(self._remove_selected)
        q_bar.addWidget(btn_del)
        q_lay.addLayout(q_bar)

        self.queue_list = _QueueListWidget()
        self.queue_list.setToolTip("Double-click to edit transition style · Use ▲/▼ to reorder · Delete to remove")
        self.queue_list.filesDropped.connect(self.filesDroppedToQueue.emit)
        self.queue_list.deletePressed.connect(self.removeQueueIndexRequested.emit)
        self.queue_list.itemDoubleClicked.connect(self._on_queue_item_edit)
        q_lay.addWidget(self.queue_list, 1)
        self.splitter.addWidget(q_widget)

        # AI Copilot Chat Box
        c_widget = QWidget()
        c_lay = QVBoxLayout(c_widget)
        c_lay.setContentsMargins(4, 0, 0, 0)
        c_lay.setSpacing(3)

        c_top = QHBoxLayout()
        c_top.setSpacing(5)
        self.ai_status_lbl = QLabel()
        c_top.addWidget(self.ai_status_lbl, 1)

        self.use_llm_chk = QCheckBox("Use LLM")
        self.use_llm_chk.setToolTip("Route chat commands through configured Local/Cloud LLM (unchecked = instant offline DSP AI)")
        c_top.addWidget(self.use_llm_chk)

        self.setup_btn = QPushButton("AI Setup")
        self.setup_btn.setStyleSheet("font-size: 10px; padding: 2px 7px; border-color: #7C4DFF; color: #E5D4FF;")
        self.setup_btn.setToolTip("Configure Local Ollama, LM Studio, Gemini, or OpenAI-compatible AI providers")
        self.setup_btn.clicked.connect(self._open_ai_setup)
        c_top.addWidget(self.setup_btn)
        c_lay.addLayout(c_top)

        self.chat_log = QTextEdit()
        self.chat_log.setReadOnly(True)
        self.chat_log.setStyleSheet("font-size: 11px;")
        c_lay.addWidget(self.chat_log, 1)

        inp_row = QHBoxLayout()
        inp_row.setSpacing(4)
        self.prompt_input = QLineEdit()
        self.prompt_input.setPlaceholderText("Ask AI DJ: 'build a harmonic set', 'filter sweep now', '126 bpm'…")
        self.prompt_input.returnPressed.connect(self._submit_prompt)
        inp_row.addWidget(self.prompt_input, 1)

        self.send_btn = QPushButton("Ask AI")
        self.send_btn.setStyleSheet("border-color: #7C4DFF; color: #E5D4FF;")
        self.send_btn.clicked.connect(self._submit_prompt)
        inp_row.addWidget(self.send_btn)
        c_lay.addLayout(inp_row)

        self.splitter.addWidget(c_widget)
        self.splitter.setSizes([280, 340])
        lay.addWidget(self.splitter, 1)

        self.set_provider_status(self._cfg, False, "")

    def set_provider_status(self, cfg: AIProviderConfig, llm_ready: bool, label: str) -> None:
        self._cfg = cfg
        self.use_llm_chk.setEnabled(llm_ready)
        self.use_llm_chk.setChecked(llm_ready)
        self.ai_status_lbl.setText(label or "● Offline DSP AI Active")
        col = "#00E676" if llm_ready else "#A3B3C9"
        self.ai_status_lbl.setStyleSheet(f"color: {col}; font-size: 10px; font-weight: 700;")

    def _open_ai_setup(self) -> None:
        dlg = AISettingsDialog(self._cfg, parent=self)
        try:
            if dlg.exec() == QDialog.DialogCode.Accepted:
                self.aiConfigUpdated.emit(dlg.get_config())
        finally:
            dlg.deleteLater()

    def set_copilot_busy(self, busy: bool) -> None:
        self._busy = busy
        self.send_btn.setEnabled(not busy)
        self.prompt_input.setEnabled(not busy)
        self.setup_btn.setEnabled(not busy)
        self.send_btn.setText("Thinking…" if busy else "Ask AI")

    def sync_defaults(self, style: str, bars: int) -> None:
        idx_s = self.style_combo.findData(style)
        if idx_s >= 0:
            self.style_combo.blockSignals(True)
            self.style_combo.setCurrentIndex(idx_s)
            self.style_combo.blockSignals(False)
        idx_b = self.bars_combo.findData(bars)
        if idx_b >= 0:
            self.bars_combo.blockSignals(True)
            self.bars_combo.setCurrentIndex(idx_b)
            self.bars_combo.blockSignals(False)

    def _on_mix_now(self) -> None:
        self.mixNowRequested.emit(self.style_combo.currentData(), int(self.bars_combo.currentData()))

    def _emit_defaults(self) -> None:
        self.styleDefaultsChanged.emit(self.style_combo.currentData(), int(self.bars_combo.currentData()))

    def _move_selected(self, delta: int) -> None:
        row = self.queue_list.currentRow()
        if row < 0:
            return
        new_row = row + delta
        if 0 <= new_row < self.queue_list.count():
            self.moveQueueItemRequested.emit(row, new_row)
            self.queue_list.setCurrentRow(new_row)

    def _remove_selected(self) -> None:
        row = self.queue_list.currentRow()
        if row >= 0:
            self.removeQueueIndexRequested.emit(row)

    def _on_queue_item_edit(self, item) -> None:
        row = self.queue_list.row(item)
        if row < 0 or row >= len(self._queue_snapshot):
            return
        cur = self._queue_snapshot[row]
        labels = [lbl for _, lbl in TRANSITION_STYLES]
        keys = [k for k, _ in TRANSITION_STYLES]
        cur_idx = keys.index(cur.style) if cur.style in keys else 0
        chosen_lbl, ok = QInputDialog.getItem(
            self,
            f"Transition Style — {cur.title}",
            "Select transition style for mixing INTO this track:",
            labels,
            cur_idx,
            False,
        )
        if not ok:
            return
        new_style = keys[labels.index(chosen_lbl)]
        bar_opts = ["4", "8", "16", "32"]
        b_idx = bar_opts.index(str(cur.bars)) if str(cur.bars) in bar_opts else 2
        chosen_bars, ok2 = QInputDialog.getItem(
            self,
            f"Transition Length — {cur.title}",
            "Bars:",
            bar_opts,
            b_idx,
            False,
        )
        if ok2:
            # Re-locate item in live queue snapshot in case Auto-Mix popped an item while modal dialog was open!
            live_row = next((i for i, q in enumerate(self._queue_snapshot) if q is cur), -1)
            if 0 <= live_row < len(self._queue_snapshot):
                self.editQueueItemRequested.emit(live_row, new_style, int(chosen_bars))

    def _submit_prompt(self) -> None:
        if self._busy:
            return
        txt = self.prompt_input.text().strip()
        if not txt:
            return
        self.prompt_input.clear()
        self.append_log("You", txt, "#00D4FF")
        self.promptSubmitted.emit(txt, self.use_llm_chk.isChecked())

    def append_log(self, sender: str, text: str, color: str = "#D1B3FF") -> None:
        safe = text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace("\n", "<br>")
        self.chat_log.append(f"<b style='color:{color};'>{sender}:</b> {safe}")

    def set_queue_items(self, items: List[AutoMixItem]) -> None:
        cur_row = self.queue_list.currentRow()
        self._queue_snapshot = list(items)
        self.queue_list.clear()
        for idx, it in enumerate(items, start=1):
            st = "Smart Adaptive" if it.style == "smart_auto" else it.style.replace("_", " ").title()
            note = f" — {it.notes}" if it.notes else ""
            self.queue_list.addItem(f"{idx}. {it.title}  [{st}, {it.bars}b]{note}")
        if 0 <= cur_row < self.queue_list.count():
            self.queue_list.setCurrentRow(cur_row)

    def set_transition_status(self, active: bool, progress: float, label: str = "") -> None:
        val = int(round(progress * 100)) if active else 0
        txt = label if label else ("Armed" if self.automix_btn.isChecked() else "Idle — ready for Auto-Mix")
        if val != self._last_prog_val:
            self._last_prog_val = val
            self.progress.setValue(val)
        if txt != self._last_prog_text:
            self._last_prog_text = txt
            self.progress.setFormat(txt)

    def set_automix_checked(self, enabled: bool) -> None:
        self.automix_btn.blockSignals(True)
        self.automix_btn.setChecked(enabled)
        self.automix_btn.setText("⚡ AUTO-MIX ON" if enabled else "⚡ AUTO-MIX")
        self.automix_btn.blockSignals(False)
