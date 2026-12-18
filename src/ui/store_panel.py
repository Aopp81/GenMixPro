"""Online Music Stores & 30s Preview Audition Hub Panel (Region-Localized)."""

from __future__ import annotations

import os
import webbrowser
from typing import Dict, List, Optional
import requests
from PyQt6.QtCore import Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..stores.store_client import (
    STORE_PORTALS,
    SUPPORTED_REGIONS,
    StoreTrackResult,
    build_store_search_url,
    detect_store_download_folders,
    detect_user_country_code,
    download_preview_clip,
    get_region_config,
    search_itunes_store,
)


class _StoreSearchWorker(QThread):
    resultsReady = pyqtSignal(list)
    failed = pyqtSignal(str)

    def __init__(self, query: str, country_code: str) -> None:
        super().__init__()
        self.query = query
        self.country_code = country_code
        self._session = requests.Session()

    def abort(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    def run(self) -> None:
        try:
            res = search_itunes_store(
                self.query,
                limit=25,
                country_code=self.country_code,
                session=self._session,
            )
            self.resultsReady.emit(res)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            try:
                self._session.close()
            except Exception:
                pass


class _PreviewDownloadWorker(QThread):
    downloaded = pyqtSignal(str, str)  # (deck_id, local_path)
    failed = pyqtSignal(str)

    def __init__(self, deck_id: str, track: StoreTrackResult, cache_dir: str) -> None:
        super().__init__()
        self.deck_id = deck_id
        self.track = track
        self.cache_dir = cache_dir
        self._session = requests.Session()

    def abort(self) -> None:
        try:
            self._session.close()
        except Exception:
            pass

    def run(self) -> None:
        try:
            path = download_preview_clip(self.track, self.cache_dir, session=self._session)
            self.downloaded.emit(self.deck_id, path)
        except Exception as exc:
            self.failed.emit(str(exc))
        finally:
            try:
                self._session.close()
            except Exception:
                pass


class StorePanel(QFrame):
    """Online Music Store Search, Official 30s Preview-to-Deck Auditioning & Purchase Folder Quick-Watch."""

    auditionFileReady = pyqtSignal(str, str)  # (deck_id, downloaded_preview_path)
    watchFolderRequested = pyqtSignal(str)    # (folder_path)
    regionChanged = pyqtSignal(str)           # (ISO2 country code, e.g. 'GB')
    statusMessage = pyqtSignal(str)

    def __init__(self, preview_cache_dir: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.preview_cache_dir = preview_cache_dir
        self._results: List[StoreTrackResult] = []
        self._search_worker: Optional[_StoreSearchWorker] = None
        self._dl_worker: Optional[_PreviewDownloadWorker] = None
        self._live_workers: List[QThread] = []
        self._store_buttons: Dict[str, QPushButton] = {}
        self._build_ui()

    def _build_ui(self) -> None:
        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 6, 8, 6)
        lay.setSpacing(5)

        # 1. Search Row (iTunes Localized Preview API + Region Selector)
        row1 = QHBoxLayout()
        row1.setSpacing(5)

        self.search_edit = QLineEdit()
        self.search_edit.setPlaceholderText("Search artist, track, or genre (e.g. 'Richie Hawtin', 'minimal techno')…")
        self.search_edit.setClearButtonEnabled(True)
        self.search_edit.returnPressed.connect(self._on_search)
        row1.addWidget(self.search_edit, 1)

        self.region_combo = QComboBox()
        self.region_combo.setToolTip("Store region (auto-detected from Windows; localizes Amazon, Apple, Qobuz & preview currency)")
        self.region_combo.setMaximumWidth(86)
        detected_cc = detect_user_country_code()
        if detected_cc not in SUPPORTED_REGIONS:
            self.region_combo.addItem(detected_cc, detected_cc)
        for cc, cfg in SUPPORTED_REGIONS.items():
            self.region_combo.addItem(cfg["label"], cc)
        self.set_country_code(detected_cc, emit_signal=False)
        self.region_combo.currentIndexChanged.connect(self._on_region_changed)
        row1.addWidget(self.region_combo)

        self.search_btn = QPushButton("Search Previews")
        self.search_btn.setStyleSheet("border-color: #00D4FF; color: #00D4FF;")
        self.search_btn.setToolTip("Search localized Apple iTunes catalog & audition 30s previews right on Deck A/B")
        self.search_btn.clicked.connect(self._on_search)
        row1.addWidget(self.search_btn)

        lay.addLayout(row1)

        # 2. Direct Localized Online Store Launchers (Beatport, Spotify, Amazon, Apple, Bandcamp, Qobuz, Juno)
        row2 = QHBoxLayout()
        row2.setSpacing(4)
        st_lbl = QLabel("STORES:")
        st_lbl.setObjectName("SectionTitle")
        row2.addWidget(st_lbl)

        for name, _tmpl, tip in STORE_PORTALS:
            btn = QPushButton(name)
            btn.setStyleSheet("font-size: 10px; padding: 2px 6px;")
            if name == "Spotify":
                btn.setStyleSheet("font-size: 10px; padding: 2px 6px; border-color: #1DB954; color: #8EF0AE;")
            btn.setToolTip(tip)
            btn.clicked.connect(lambda _c, n=name: self._open_store(n))
            self._store_buttons[name] = btn
            row2.addWidget(btn)

        row2.addStretch(1)
        lay.addLayout(row2)
        self._refresh_store_tooltips()

        # 3. Search Results Table
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Track", "Artist", "Genre", "Price"])
        self.table.setAlternatingRowColors(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.verticalHeader().setDefaultSectionSize(23)

        hdr = self.table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Interactive)
        self.table.setColumnWidth(1, 150)
        self.table.setColumnWidth(2, 100)
        self.table.setColumnWidth(3, 68)
        self.table.cellDoubleClicked.connect(lambda _r, _c: self._audition_selected("AUTO"))
        lay.addWidget(self.table, 1)

        # 4. Audition & Purchase Folder Quick-Import Row
        row4 = QHBoxLayout()
        row4.setSpacing(5)

        self.aud_a_btn = QPushButton("Preview → A")
        self.aud_a_btn.setStyleSheet("border-color: #00D4FF; color: #00D4FF; font-size: 11px;")
        self.aud_a_btn.setToolTip("Download official 30s preview clip & load onto Deck A to test mixing!")
        self.aud_a_btn.clicked.connect(lambda: self._audition_selected("A"))
        row4.addWidget(self.aud_a_btn)

        self.aud_b_btn = QPushButton("Preview → B")
        self.aud_b_btn.setStyleSheet("border-color: #FF9500; color: #FF9500; font-size: 11px;")
        self.aud_b_btn.setToolTip("Download official 30s preview clip & load onto Deck B to test mixing!")
        self.aud_b_btn.clicked.connect(lambda: self._audition_selected("B"))
        row4.addWidget(self.aud_b_btn)

        self.buy_btn = QPushButton("Buy Page ↗")
        self.buy_btn.setStyleSheet("font-size: 11px;")
        self.buy_btn.setToolTip("Open selected track's localized official store page in your browser")
        self.buy_btn.clicked.connect(self._open_selected_buy_page)
        row4.addWidget(self.buy_btn)

        dl_lbl = QLabel("IMPORT:")
        dl_lbl.setObjectName("SectionTitle")
        row4.addWidget(dl_lbl)

        self.folder_combo = QComboBox()
        for label, path in detect_store_download_folders():
            self.folder_combo.addItem(label, path)
        row4.addWidget(self.folder_combo, 1)

        watch_dl_btn = QPushButton("Watch Folder")
        watch_dl_btn.setToolTip("Import downloaded MP3/WAV/M4A/AIFF purchases and auto-watch for new buys")
        watch_dl_btn.clicked.connect(self._on_watch_purchase_folder)
        row4.addWidget(watch_dl_btn)
        lay.addLayout(row4)

    def current_country_code(self) -> str:
        return str(self.region_combo.currentData() or detect_user_country_code())

    def set_country_code(self, cc: str, emit_signal: bool = True) -> None:
        norm_cc, _ = get_region_config(cc)
        idx = self.region_combo.findData(norm_cc)
        if idx < 0:
            self.region_combo.addItem(norm_cc, norm_cc)
            idx = self.region_combo.findData(norm_cc)
        if idx >= 0:
            self.region_combo.blockSignals(not emit_signal)
            self.region_combo.setCurrentIndex(idx)
            self.region_combo.blockSignals(False)
            self._refresh_store_tooltips()

    def _on_region_changed(self) -> None:
        cc = self.current_country_code()
        self._refresh_store_tooltips()
        self.regionChanged.emit(cc)
        self.statusMessage.emit(f"Online Stores region set to {self.region_combo.currentText()}.")

    def _refresh_store_tooltips(self) -> None:
        cc, rcfg = get_region_config(self.current_country_code())
        for name, _tmpl, base_tip in STORE_PORTALS:
            btn = self._store_buttons.get(name)
            if not btn:
                continue
            if name == "Amazon MP3":
                btn.setToolTip(f"Search Amazon Digital Music ({rcfg['amazon_domain']})")
            elif name == "Apple iTunes":
                btn.setToolTip(f"Search Apple Music / iTunes (music.apple.com/{rcfg['apple_cc']})")
            elif name == "Qobuz":
                btn.setToolTip(f"Search Qobuz Download Store (qobuz.com/{rcfg['qobuz_locale']} · WAV/FLAC)")
            else:
                btn.setToolTip(base_tip)

    def _open_store(self, store_name: str) -> None:
        cc = self.current_country_code()
        url = build_store_search_url(store_name, self.search_edit.text(), country_code=cc)
        webbrowser.open(url)
        self.statusMessage.emit(f"Opened {store_name} ({cc}) in browser — {url}")

    def _retire_worker(self, w: QThread) -> None:
        if w in self._live_workers:
            self._live_workers.remove(w)
        if self._search_worker is w:
            self._search_worker = None
        if self._dl_worker is w:
            self._dl_worker = None
        w.deleteLater()

    def _on_search(self) -> None:
        q = self.search_edit.text().strip()
        if not q:
            return
        if self._search_worker is not None and self._search_worker.isRunning():
            return
        cc = self.current_country_code()
        self.search_btn.setEnabled(False)
        self.search_btn.setText("Searching…")
        self.statusMessage.emit(f"Searching iTunes Store ({cc}) previews for '{q}'…")
        w = _StoreSearchWorker(q, cc)
        self._search_worker = w
        self._live_workers.append(w)
        w.resultsReady.connect(self._on_results)
        w.failed.connect(self._on_search_failed)
        w.finished.connect(lambda worker=w: self._retire_worker(worker))
        w.start()

    def _on_results(self, results: List[StoreTrackResult]) -> None:
        self.search_btn.setEnabled(True)
        self.search_btn.setText("Search Previews")
        self._results = results
        self.table.clearSelection()
        self.table.setCurrentCell(-1, -1)
        self.table.setRowCount(len(results))
        for r, item in enumerate(results):
            self.table.setItem(r, 0, QTableWidgetItem(item.title))
            self.table.setItem(r, 1, QTableWidgetItem(item.artist))
            self.table.setItem(r, 2, QTableWidgetItem(item.genre))
            p_it = QTableWidgetItem(item.price)
            p_it.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
            self.table.setItem(r, 3, p_it)
        if results:
            self.statusMessage.emit(f"Found {len(results)} store tracks — click 'Preview → A / B' to audition on a deck!")
        else:
            self.statusMessage.emit(f"No store previews found for '{self.search_edit.text().strip()}'.")

    def _on_search_failed(self, err: str) -> None:
        self.search_btn.setEnabled(True)
        self.search_btn.setText("Search Previews")
        self.statusMessage.emit(f"Store search failed: {err}")

    def _selected_result(self) -> Optional[StoreTrackResult]:
        sel = self.table.selectionModel()
        if sel is None or not sel.hasSelection():
            return None
        row = self.table.currentRow()
        if 0 <= row < len(self._results):
            return self._results[row]
        return None

    def _audition_selected(self, deck_id: str) -> None:
        res = self._selected_result()
        if res is None:
            return
        if not res.preview_url:
            self.statusMessage.emit("No audio preview available for this track.")
            return
        if self._dl_worker is not None and self._dl_worker.isRunning():
            return
        self.aud_a_btn.setEnabled(False)
        self.aud_b_btn.setEnabled(False)
        dest_lbl = "Auto Deck" if deck_id.upper() == "AUTO" else f"Deck {deck_id}"
        self.statusMessage.emit(f"Fetching 30s official preview '{res.title}' → {dest_lbl}…")
        w = _PreviewDownloadWorker(deck_id, res, self.preview_cache_dir)
        self._dl_worker = w
        self._live_workers.append(w)
        w.downloaded.connect(self._on_preview_ready)
        w.failed.connect(self._on_preview_failed)
        w.finished.connect(lambda worker=w: self._retire_worker(worker))
        w.start()

    def _on_preview_ready(self, deck_id: str, path: str) -> None:
        self.aud_a_btn.setEnabled(True)
        self.aud_b_btn.setEnabled(True)
        self.auditionFileReady.emit(deck_id, path)

    def _on_preview_failed(self, err: str) -> None:
        self.aud_a_btn.setEnabled(True)
        self.aud_b_btn.setEnabled(True)
        self.statusMessage.emit(f"Preview fetch failed: {err}")

    def _open_selected_buy_page(self) -> None:
        res = self._selected_result()
        if res and res.store_url and res.store_url.lower().startswith(("https://", "http://")):
            webbrowser.open(res.store_url)

    def _on_watch_purchase_folder(self) -> None:
        path = self.folder_combo.currentData()
        if path and os.path.isdir(path):
            self.watchFolderRequested.emit(path)

    def stop_workers(self) -> None:
        for w in list(self._live_workers):
            if isinstance(w, (_PreviewDownloadWorker, _StoreSearchWorker)):
                w.abort()
            if w.isRunning():
                w.wait(2500)
