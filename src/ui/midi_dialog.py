"""Hardware DJ Controller MIDI Manager & Interactive MIDI Learn Dialog."""

from __future__ import annotations

import os
from typing import Dict
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..midi.midi_controller import MidiControllerManager
from ..midi.presets import CONTROLLER_PRESETS, DJ_ACTIONS, MidiBinding, auto_detect_preset


class MidiManagerDialog(QDialog):
    """Connect Pioneer/Numark/Denon/Traktor USB-MIDI controllers, pick presets, or run 1-click MIDI Learn."""

    def __init__(self, midi_mgr: MidiControllerManager, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.midi_mgr = midi_mgr
        self.setWindowTitle("Hardware DJ Controller MIDI Setup (Pioneer / Numark / Denon / Traktor)")
        self.resize(740, 580)
        self._learn_btns: Dict[str, QPushButton] = {}
        self._learning_action: str = ""

        self._build_ui()
        self._refresh_devices()
        self._refresh_table()

        self.midi_mgr.activityPulse.connect(self._on_midi_activity)
        self.midi_mgr.learnedBinding.connect(self._on_learned_binding)

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setSpacing(8)

        note = QLabel(
            "Connect Pioneer DJ (DDJ-FLX10 / FLX4 / 400 / 1000), Numark (Mixtrack / NS4FX), Denon DJ, "
            "or NI Traktor Kontrol (switch to MIDI Mode via Shift+Mode / Controller Editor) via USB.\n"
            "Tip: Close Rekordbox/Serato/Traktor first so Windows grants MIDI access, and select your controller "
            "in AUDIO OUT for 4-channel Master + Headphone Cue (PFL)."
        )
        note.setWordWrap(True)
        note.setStyleSheet("color: #A3B3C9; font-size: 11px; background: #0E1118; border: 1px solid #222B3B; border-radius: 4px; padding: 6px;")
        lay.addWidget(note)

        # Device Connection Box
        dev_box = QFrame()
        dev_box.setObjectName("SubBox")
        dev_lay = QVBoxLayout(dev_box)
        dev_lay.setContentsMargins(8, 6, 8, 6)
        dev_lay.setSpacing(6)

        row1 = QHBoxLayout()
        row1.setSpacing(6)
        row1.addWidget(QLabel("MIDI Input:"))
        self.in_combo = QComboBox()
        self.in_combo.setMinimumWidth(200)
        self.in_combo.currentTextChanged.connect(self._on_in_selected)
        row1.addWidget(self.in_combo, 1)

        row1.addWidget(QLabel("MIDI Out (LEDs):"))
        self.out_combo = QComboBox()
        self.out_combo.setMinimumWidth(180)
        row1.addWidget(self.out_combo, 1)

        ref_btn = QPushButton("↻ Refresh")
        ref_btn.clicked.connect(self._refresh_devices)
        row1.addWidget(ref_btn)
        dev_lay.addLayout(row1)

        row2 = QHBoxLayout()
        row2.setSpacing(6)
        self.connect_btn = QPushButton("Connect Controller")
        self.connect_btn.setStyleSheet("border-color: #00E676; color: #A7FFDA;")
        self.connect_btn.clicked.connect(self._on_connect)
        row2.addWidget(self.connect_btn)

        self.disconn_btn = QPushButton("Disconnect")
        self.disconn_btn.clicked.connect(self._on_disconnect)
        row2.addWidget(self.disconn_btn)

        self.conn_status = QLabel("Not connected")
        self.conn_status.setStyleSheet("color: #A3B3C9; font-size: 11px;")
        row2.addWidget(self.conn_status, 1)
        dev_lay.addLayout(row2)
        lay.addWidget(dev_box)

        # Preset & Custom Mapping Bar
        pr_row = QHBoxLayout()
        pr_row.setSpacing(6)
        pr_row.addWidget(QLabel("Controller Preset:"))
        self.preset_combo = QComboBox()
        for key, (label, _b) in CONTROLLER_PRESETS.items():
            self.preset_combo.addItem(label, key)
        idx = self.preset_combo.findData(self.midi_mgr.preset_key)
        if idx >= 0:
            self.preset_combo.setCurrentIndex(idx)
        pr_row.addWidget(self.preset_combo, 1)

        apply_pr_btn = QPushButton("Load Preset")
        apply_pr_btn.clicked.connect(self._on_load_preset)
        pr_row.addWidget(apply_pr_btn)

        save_btn = QPushButton("Save Mapping")
        save_btn.setToolTip("Save your custom MIDI Learn bindings for next launch")
        save_btn.clicked.connect(self._on_save_mapping)
        pr_row.addWidget(save_btn)

        imp_btn = QPushButton("Import JSON")
        imp_btn.clicked.connect(self._on_import_json)
        pr_row.addWidget(imp_btn)

        exp_btn = QPushButton("Export JSON")
        exp_btn.clicked.connect(self._on_export_json)
        pr_row.addWidget(exp_btn)
        lay.addLayout(pr_row)

        # Interactive Mapping + MIDI Learn Table
        self.table = QTableWidget(len(DJ_ACTIONS), 4)
        self.table.setHorizontalHeaderLabels(["DJ Control", "Assigned MIDI", "Learn", "Clear"])
        self.table.setAlternatingRowColors(True)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(26)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        self.table.setColumnWidth(1, 175)
        self.table.setColumnWidth(2, 110)
        self.table.setColumnWidth(3, 58)

        for r, (action_id, label, _kind) in enumerate(DJ_ACTIONS):
            self.table.setItem(r, 0, QTableWidgetItem(label))
            bind_it = QTableWidgetItem("—")
            bind_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(r, 1, bind_it)

            l_btn = QPushButton("MIDI Learn")
            l_btn.setStyleSheet("font-size: 10px; padding: 2px 6px;")
            l_btn.clicked.connect(lambda _c, aid=action_id: self._toggle_learn(aid))
            self._learn_btns[action_id] = l_btn
            self.table.setCellWidget(r, 2, l_btn)

            c_btn = QPushButton("✕")
            c_btn.setStyleSheet("font-size: 10px; padding: 2px; color: #FF6B81;")
            c_btn.clicked.connect(lambda _c, aid=action_id: self._clear_action(aid))
            self.table.setCellWidget(r, 3, c_btn)

        lay.addWidget(self.table, 1)

        # Bottom Live MIDI Monitor & Close Button
        bot = QHBoxLayout()
        self.monitor_lbl = QLabel("Live MIDI Monitor: waiting for controller input…")
        self.monitor_lbl.setObjectName("ReadoutMono")
        bot.addWidget(self.monitor_lbl, 1)

        close_btn = QPushButton("Done")
        close_btn.setFixedWidth(84)
        close_btn.clicked.connect(self.accept)
        bot.addWidget(close_btn)
        lay.addLayout(bot)

        self._update_conn_status()

    def _refresh_devices(self) -> None:
        self.in_combo.blockSignals(True)
        self.in_combo.clear()
        inputs = self.midi_mgr.list_inputs()
        if not inputs:
            self.in_combo.addItem("(No USB-MIDI Controllers Detected)", None)
        else:
            for dev_id, name in inputs:
                self.in_combo.addItem(name, dev_id)
            if self.midi_mgr.midi_in.is_open:
                idx = self.in_combo.findText(self.midi_mgr.midi_in.device_name)
                if idx >= 0:
                    self.in_combo.setCurrentIndex(idx)
        self.in_combo.blockSignals(False)

        self.out_combo.blockSignals(True)
        self.out_combo.clear()
        self.out_combo.addItem("(None — No LED Feedback)", None)
        for dev_id, name in self.midi_mgr.list_outputs():
            self.out_combo.addItem(name, dev_id)
        if self.midi_mgr.midi_out.is_open:
            idx = self.out_combo.findText(self.midi_mgr.midi_out.device_name)
            if idx >= 0:
                self.out_combo.setCurrentIndex(idx)
        self.out_combo.blockSignals(False)

    def _on_in_selected(self, name: str) -> None:
        if not name or name.startswith("("):
            return
        # Auto-match MIDI Output LED port with same name if present
        idx_out = self.out_combo.findText(name)
        if idx_out >= 0:
            self.out_combo.setCurrentIndex(idx_out)
        # Auto-suggest matching controller preset
        guessed = auto_detect_preset(name)
        idx_p = self.preset_combo.findData(guessed)
        if idx_p >= 0:
            self.preset_combo.setCurrentIndex(idx_p)

    def _on_connect(self) -> None:
        in_id = self.in_combo.currentData()
        if in_id is None:
            self.conn_status.setText("No MIDI Input device available — plug in USB controller and click Refresh.")
            self.conn_status.setStyleSheet("color: #FFEA00; font-size: 11px;")
            return
        in_name = self.in_combo.currentText()
        ok, msg = self.midi_mgr.connect_input(int(in_id), in_name)
        out_id = self.out_combo.currentData()
        if ok:
            if out_id is not None:
                ok_out, msg_out = self.midi_mgr.connect_output(int(out_id), self.out_combo.currentText())
                if not ok_out:
                    msg = f"{msg} (LED Out warning: {msg_out})"
            else:
                self.midi_mgr._clear_all_leds()
                self.midi_mgr.midi_out.close()
        self._update_conn_status()
        if not ok or "warning:" in msg:
            self.conn_status.setText(msg)
            self.conn_status.setStyleSheet(f"color: {'#FFEA00' if ok else '#FF6B81'}; font-size: 11px;")

    def _on_disconnect(self) -> None:
        self.midi_mgr.disconnect_all()
        self._update_conn_status()

    def _update_conn_status(self) -> None:
        if self.midi_mgr.midi_in.is_open:
            led_s = f" + LEDs ({self.midi_mgr.midi_out.device_name})" if self.midi_mgr.midi_out.is_open else ""
            self.conn_status.setText(f"● Connected: {self.midi_mgr.midi_in.device_name}{led_s}")
            self.conn_status.setStyleSheet("color: #00E676; font-size: 11px; font-weight: 700;")
        else:
            self.conn_status.setText("Not connected")
            self.conn_status.setStyleSheet("color: #A3B3C9; font-size: 11px;")

    def _on_load_preset(self) -> None:
        key = str(self.preset_combo.currentData() or "pioneer_ddj")
        self.midi_mgr.load_preset(key)
        # Remove stale custom mapping file so the chosen preset persists on next launch
        custom_path = os.path.join(self.midi_mgr.mappings_dir, "user_midi_mapping.json")
        if os.path.isfile(custom_path):
            try:
                os.remove(custom_path)
            except OSError:
                pass
        self._refresh_table()
        self.monitor_lbl.setText(f"Loaded preset: {self.preset_combo.currentText()}")

    def _on_save_mapping(self) -> None:
        try:
            p = self.midi_mgr.save_custom_mapping()
            self.monitor_lbl.setText(f"Saved custom MIDI mapping → {p}")
        except OSError as exc:
            self.monitor_lbl.setText(f"Failed to save MIDI mapping: {exc}")

    def _on_import_json(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Import MIDI Mapping JSON", self.midi_mgr.mappings_dir, "JSON (*.json)")
        if not path:
            return
        if self.midi_mgr.load_custom_mapping(path):
            idx = self.preset_combo.findData(self.midi_mgr.preset_key)
            if idx >= 0:
                self.preset_combo.setCurrentIndex(idx)
            self._refresh_table()
            try:
                self.midi_mgr.save_custom_mapping()
            except OSError:
                pass
            self.monitor_lbl.setText(f"Imported MIDI mapping from {path}")
        else:
            self.monitor_lbl.setText(f"Failed to import MIDI mapping: invalid or unreadable file ({os.path.basename(path)})")

    def _on_export_json(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Export MIDI Mapping JSON", self.midi_mgr.mappings_dir, "JSON (*.json)")
        if path:
            try:
                self.midi_mgr.save_custom_mapping(path)
                self.monitor_lbl.setText(f"Exported MIDI mapping → {path}")
            except OSError as exc:
                self.monitor_lbl.setText(f"Failed to export MIDI mapping: {exc}")

    def _toggle_learn(self, action_id: str) -> None:
        if self._learning_action == action_id:
            self.midi_mgr.cancel_learn()
            self._learning_action = ""
            self._reset_learn_buttons()
            return
        self._learning_action = action_id
        self.midi_mgr.start_learn(action_id)
        self._reset_learn_buttons()
        btn = self._learn_btns.get(action_id)
        if btn:
            btn.setText("Move Control…")
            btn.setStyleSheet("background: #00A8CC; color: #041017; font-size: 10px; font-weight: 800; padding: 2px 4px;")
        self.monitor_lbl.setText(f"MIDI LEARN active for '{action_id}' — move a knob/fader or press a button on your controller!")

    def _reset_learn_buttons(self) -> None:
        for btn in self._learn_btns.values():
            btn.setText("MIDI Learn")
            btn.setStyleSheet("font-size: 10px; padding: 2px 6px;")

    def _on_learned_binding(self, action_id: str, binding: MidiBinding) -> None:
        self._learning_action = ""
        self._reset_learn_buttons()
        self._refresh_table()
        try:
            self.midi_mgr.save_custom_mapping()
            self.monitor_lbl.setText(f"Mapped '{action_id}' → {binding.describe()} (saved!)")
        except OSError as exc:
            self.monitor_lbl.setText(f"Mapped '{action_id}' → {binding.describe()} (save failed: {exc})")

    def _clear_action(self, action_id: str) -> None:
        self.midi_mgr.clear_binding(action_id)
        self._refresh_table()
        try:
            self.midi_mgr.save_custom_mapping()
        except OSError:
            pass

    def _refresh_table(self) -> None:
        for r, (action_id, _label, _kind) in enumerate(DJ_ACTIONS):
            b = self.midi_mgr.bindings.get(action_id)
            it = self.table.item(r, 1)
            if it:
                it.setText(b.describe() if b else "—")

    def _on_midi_activity(self, line: str) -> None:
        if not self._learning_action:
            self.monitor_lbl.setText(f"Live MIDI: {line}")

    def _cleanup_dialog(self) -> None:
        self.midi_mgr.cancel_learn()
        self._learning_action = ""
        try:
            self.midi_mgr.activityPulse.disconnect(self._on_midi_activity)
            self.midi_mgr.learnedBinding.disconnect(self._on_learned_binding)
        except Exception:
            pass

    def done(self, result: int) -> None:
        self._cleanup_dialog()
        super().done(result)

    def closeEvent(self, event) -> None:
        self._cleanup_dialog()
        super().closeEvent(event)
