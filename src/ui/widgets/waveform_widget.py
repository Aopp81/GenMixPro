"""High-Performance Traktor RGB Spectrum Waveforms:
- ScrollingWaveformWidget: Vectorized NumPy peak-pooled QImage rasterization + dirty checking
- OverviewWaveformWidget: Static QPixmap cache (zero per-pixel Python loop in paintEvent!)
- Both display Beatgrids, Active Loops, Hot Cues, Mix-In/Out, and Main CUE markers
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Tuple
import numpy as np
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QImage, QPainter, QPen, QPixmap, QPolygonF
from PyQt6.QtWidgets import QWidget

from ...ai.transition_planner import summarize_landscape
from ...models import CuePoint, TrackAnalysis


_SECTION_COLORS = {
    "intro": QColor(0, 212, 255, 195),      # Cyan
    "groove": QColor(59, 130, 246, 155),    # Blue
    "breakdown": QColor(168, 85, 247, 215), # Purple
    "buildup": QColor(245, 158, 11, 215),   # Amber
    "drop": QColor(239, 68, 68, 205),       # Coral Red
    "outro": QColor(16, 185, 129, 205),     # Emerald
}


def _rgb_colors_vectorized(wf: np.ndarray) -> np.ndarray:
    """Vectorized 3-band spectral energy (N, 3) -> uint8 (N, 3) [B, G, R] for Qt Format_RGB32."""
    low = wf[:, 0]
    mid = wf[:, 1]
    high = wf[:, 2]
    r = np.clip(low * 255.0 + mid * 45.0 + high * 70.0, 20.0, 255.0).astype(np.uint8)
    g = np.clip(low * 75.0 + mid * 235.0 + high * 170.0, 25.0, 255.0).astype(np.uint8)
    b = np.clip(low * 30.0 + mid * 150.0 + high * 255.0, 35.0, 255.0).astype(np.uint8)
    return np.stack([b, g, r], axis=1)


class ScrollingWaveformWidget(QWidget):
    """High-res scrolling RGB waveform centered on the playhead using vectorized NumPy rasterization."""

    scrubRequested = pyqtSignal(float)

    def __init__(self, accent_color: str = "#00D4FF", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.accent = QColor(accent_color)
        self.analysis: Optional[TrackAnalysis] = None
        self._analysis_error: bool = False
        self._preview_hires: Optional[np.ndarray] = None
        self._preview_hop_sec: float = 0.015
        self._beat_grid: Optional[np.ndarray] = None
        self._downbeat_idx: int = 0
        self.position_sec: float = 0.0
        self.duration_sec: float = 0.0
        self.cue_sec: float = 0.0
        self.loop_active: bool = False
        self.loop_start_sec: float = 0.0
        self.loop_end_sec: float = 0.0
        self.hot_cues: Dict[int, CuePoint] = {}

        self.window_sec: float = 8.0
        self._dragging = False
        self._last_x = 0.0
        self._last_sig: Optional[Tuple] = None

        self.setMinimumHeight(80)
        self.setCursor(Qt.CursorShape.OpenHandCursor)
        self.setToolTip("Drag left/right to scrub · Scroll wheel to zoom beatgrid")

    def set_track_data(
        self,
        analysis: Optional[TrackAnalysis],
        duration_sec: float,
        analysis_error: bool = False,
    ) -> None:
        self.analysis = analysis
        self._analysis_error = bool(analysis_error)
        # Always drop any prior track's instant preview so Track 1 never flashes on Track 2!
        self._preview_hires = None
        self._beat_grid = None
        self._downbeat_idx = 0
        if analysis is not None and analysis.beat_times and len(analysis.beat_times) >= 4:
            arr = np.asarray(analysis.beat_times, dtype=np.float64)
            if arr.ndim == 1 and np.all(np.isfinite(arr)) and np.all(np.diff(arr) > 0.10):
                self._beat_grid = arr
                off = float(analysis.downbeat_offset) if math.isfinite(analysis.downbeat_offset) else float(arr[0])
                self._downbeat_idx = int(np.argmin(np.abs(arr - off))) % 4
        self.duration_sec = duration_sec
        self._last_sig = None
        self.update()

    def set_preview_waveform(self, hires_rgb: Optional[np.ndarray], hop_sec: float, duration_sec: float) -> None:
        if self.analysis is not None:
            return
        self._preview_hires = hires_rgb
        self._preview_hop_sec = max(0.002, float(hop_sec))
        self.duration_sec = duration_sec
        self._last_sig = None
        self.update()

    def update_state(
        self,
        pos_sec: float,
        loop_active: bool,
        loop_start_sec: float,
        loop_end_sec: float,
        hot_cues: Dict[int, CuePoint],
        cue_sec: float = 0.0,
    ) -> None:
        cue_sig = tuple((k, round(v.time_sec, 2), v.color) for k, v in sorted(hot_cues.items()))
        sig = (
            round(pos_sec, 3),
            loop_active,
            round(loop_start_sec, 3),
            round(loop_end_sec, 3),
            round(cue_sec, 2),
            cue_sig,
        )
        if sig == self._last_sig:
            return
        self._last_sig = sig
        self.position_sec = pos_sec
        self.loop_active = loop_active
        self.loop_start_sec = loop_start_sec
        self.loop_end_sec = loop_end_sec
        self.hot_cues = hot_cues
        self.cue_sec = cue_sec
        self.update()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta > 0:
            self.window_sec = max(2.5, self.window_sec * 0.85)
        else:
            self.window_sec = min(22.0, self.window_sec * 1.18)
        self._last_sig = None
        self.update()
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._last_x = event.position().x()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging and self.width() > 0:
            dx = event.position().x() - self._last_x
            self._last_x = event.position().x()
            delta_sec = -(dx / float(self.width())) * self.window_sec
            self.scrubRequested.emit(delta_sec)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        w = self.width()
        h = self.height()
        if w < 4 or h < 4:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        pw = max(4, int(round(w * dpr)))
        ph = max(4, int(round(h * dpr)))
        pmid_y = ph // 2

        t_start = self.position_sec - self.window_sec * 0.5
        t_end = self.position_sec + self.window_sec * 0.5
        px_per_sec = w / max(0.1, self.window_sec)
        ppx_per_sec = pw / max(0.1, self.window_sec)

        an = self.analysis
        wf = an.hires_rgb if (an is not None and an.hires_rgb is not None and len(an.hires_rgb) > 0) else self._preview_hires
        hop = max(0.002, an.hires_hop_sec) if (an is not None and an.hires_rgb is not None and len(an.hires_rgb) > 0) else self._preview_hop_sec
        if wf is not None and len(wf) > 0:
            # Vectorized HiDPI NumPy BGRA image rasterization
            img_buf = np.empty((ph, pw, 4), dtype=np.uint8)
            img_buf[:, :, 0] = 16  # B (#090B10)
            img_buf[:, :, 1] = 11  # G
            img_buf[:, :, 2] = 9   # R
            img_buf[:, :, 3] = 255
            # Centerline
            img_buf[pmid_y, :, 0] = 46
            img_buf[pmid_y, :, 1] = 32
            img_buf[pmid_y, :, 2] = 24

            n_bins = len(wf)

            xs = np.arange(pw, dtype=np.float64)
            secs0 = t_start + (xs / ppx_per_sec)
            secs1 = t_start + ((xs + 1.0) / ppx_per_sec)
            b0 = np.floor(secs0 / hop).astype(np.int64)
            b1 = np.maximum(b0 + 1, np.ceil(secs1 / hop).astype(np.int64))

            valid = (b1 > 0) & (b0 < n_bins)
            if np.any(valid):
                vx = np.where(valid)[0]
                vb0 = np.clip(b0[valid], 0, n_bins - 1)
                vb1 = np.clip(b1[valid], 1, n_bins)

                if int(np.max(vb1 - vb0)) <= 1:
                    cols_wf = wf[vb0]
                else:
                    vmid = (vb0 + vb1 - 1) // 2
                    vend = np.maximum(vb0, vb1 - 1)
                    cols_wf = np.maximum(np.maximum(wf[vb0], wf[vmid]), wf[vend])

                cols_wf = np.clip(np.nan_to_num(cols_wf, nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
                amps = np.maximum(cols_wf[:, 0], np.maximum(cols_wf[:, 1] * 0.92, cols_wf[:, 2] * 0.85))
                bar_h = np.clip((amps ** 0.85) * (ph * 0.44), 1.0, pmid_y - 1).astype(np.int32)
                bgr = _rgb_colors_vectorized(cols_wf)

                y_dist = np.abs(np.arange(ph, dtype=np.int32)[:, None] - pmid_y)
                mask = y_dist <= bar_h[None, :]
                sub = img_buf[:, vx, :3]
                sub[mask] = np.broadcast_to(bgr[None, :, :], (ph, len(vx), 3))[mask]
                img_buf[:, vx, :3] = sub

            qimg = QImage(img_buf.data, pw, ph, pw * 4, QImage.Format.Format_RGB32)
            qimg.setDevicePixelRatio(dpr)
            p.drawImage(QRectF(0.0, 0.0, float(w), float(h)), qimg)

            # Active Loop Region Overlay (only draw boundary lines when actual start/end are on-screen!)
            if self.loop_active and self.loop_end_sec > self.loop_start_sec:
                lx1 = (self.loop_start_sec - t_start) * px_per_sec
                lx2 = (self.loop_end_sec - t_start) * px_per_sec
                if lx2 >= 0 and lx1 <= w:
                    x1 = max(0.0, lx1)
                    x2 = min(float(w), lx2)
                    p.fillRect(QRectF(x1, 1, x2 - x1, h - 2), QColor(0, 230, 118, 42))
                    p.setPen(QPen(QColor("#00E676"), 1.5))
                    if 0.0 <= lx1 <= w:
                        p.drawLine(int(lx1), 1, int(lx1), h - 1)
                    if 0.0 <= lx2 <= w:
                        p.drawLine(int(lx2), 1, int(lx2), h - 1)

            # Beatgrid Ticks & Bar Downbeats (uses actual kick-locked/elastic beat_times when available!)
            if an is not None and self._beat_grid is not None and self._beat_grid.size >= 4:
                pen_bar = QPen(QColor(255, 255, 255, 145), 1.4)
                pen_beat = QPen(QColor(148, 163, 184, 60), 1.0)
                grid = self._beat_grid
                db_idx = self._downbeat_idx
                i0 = max(0, int(np.searchsorted(grid, t_start, side="left")))
                i1 = min(grid.size, int(np.searchsorted(grid, t_end, side="right")))
                for b_idx in range(i0, i1):
                    bt = float(grid[b_idx])
                    bx = (bt - t_start) * px_per_sec
                    if 0 <= bx <= w:
                        p.setPen(pen_bar if ((b_idx - db_idx) % 4 == 0) else pen_beat)
                        p.drawLine(int(bx), 2, int(bx), h - 2)
            elif an is not None and math.isfinite(an.bpm) and math.isfinite(an.downbeat_offset):
                beat_sec = 60.0 / max(40.0, an.bpm)
                offset = an.downbeat_offset
                first_beat = int(np.floor((t_start - offset) / beat_sec))
                last_beat = int(np.ceil((t_end - offset) / beat_sec))
                pen_bar = QPen(QColor(255, 255, 255, 135), 1.4)
                pen_beat = QPen(QColor(148, 163, 184, 55), 1.0)
                for b in range(first_beat, last_beat + 1):
                    bt = offset + b * beat_sec
                    if bt < 0.0 or bt > self.duration_sec:
                        continue
                    bx = (bt - t_start) * px_per_sec
                    if 0 <= bx <= w:
                        p.setPen(pen_bar if (b % 4 == 0) else pen_beat)
                        p.drawLine(int(bx), 2, int(bx), h - 2)
            elif an is None:
                p.setPen(QColor("#FFB74D" if self._analysis_error else "#94A3B8"))
                p.setFont(QFont("Segoe UI", 8))
                badge_txt = "Analysis unavailable" if self._analysis_error else "Analyzing BPM / Key…"
                p.drawText(QRectF(w - 150, 3, 144, 16), Qt.AlignmentFlag.AlignRight, badge_txt)
        else:
            p.fillRect(0, 0, w, h, QColor("#090B10"))
            p.setPen(QColor("#7D8FA8"))
            p.setFont(QFont("Segoe UI", 10))
            if self.duration_sec > 0.1 and self._analysis_error:
                msg = "Analysis unavailable (audio playback ready)"
            elif self.duration_sec > 0.1:
                msg = "Analyzing waveform & beatgrid…"
            else:
                msg = "Drop audio (WAV / MP3 / M4A / FLAC / AIFF / OGG) or load from Library / Stores"
            p.drawText(
                QRectF(0, 0, w, h),
                Qt.AlignmentFlag.AlignCenter,
                msg,
            )

        # Main CUE Marker (White/Orange diamond)
        if self.duration_sec > 0.1:
            mcx = (self.cue_sec - t_start) * px_per_sec
            if -8 <= mcx <= w + 8:
                p.setPen(QPen(QColor("#FFFFFF"), 1.2, Qt.PenStyle.DotLine))
                p.drawLine(int(mcx), 0, int(mcx), h)

        # Hot Cue Flags
        for cue in self.hot_cues.values():
            cx = (cue.time_sec - t_start) * px_per_sec
            if -10 <= cx <= w + 10:
                c = QColor(cue.color)
                p.setPen(QPen(c, 1.5))
                p.drawLine(int(cx), 0, int(cx), h)
                tri = QPolygonF([QPointF(cx, 1), QPointF(cx + 11, 1), QPointF(cx, 12)])
                p.setBrush(c)
                p.drawPolygon(tri)

        # Border & Center Playhead Needle (clear brush left over from cue flags!)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(QColor("#1B2230"), 1))
        p.drawRect(0, 0, w - 1, h - 1)
        p.setPen(QPen(QColor("#FF3D57"), 2.0))
        p.drawLine(w // 2, 0, w // 2, h)


class OverviewWaveformWidget(QWidget):
    """Full-track RGB overview stripe cached in a QPixmap (zero per-frame Python pixel loops!)."""

    seekRequested = pyqtSignal(float)

    def __init__(self, accent_color: str = "#00D4FF", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.accent = QColor(accent_color)
        self.analysis: Optional[TrackAnalysis] = None
        self._preview_overview: Optional[np.ndarray] = None
        self.position_sec: float = 0.0
        self.duration_sec: float = 0.0
        self.cue_sec: float = 0.0
        self.hot_cues: Dict[int, CuePoint] = {}

        self._cache_pixmap: Optional[QPixmap] = None
        self._cache_size: Tuple[int, int, float] = (0, 0, 1.0)
        self._last_sig: Optional[Tuple] = None

        self.setFixedHeight(30)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip("Click or drag anywhere to seek")

    def set_track_data(
        self,
        analysis: Optional[TrackAnalysis],
        duration_sec: float,
        analysis_error: bool = False,
    ) -> None:
        self.analysis = analysis
        # Always clear stale preview overview when switching tracks
        self._preview_overview = None
        self.duration_sec = duration_sec
        self._cache_pixmap = None
        self._last_sig = None
        land = summarize_landscape(analysis)
        if land:
            self.setToolTip(
                f"Click or drag anywhere to seek\n"
                f"Musical Landscape: {land}\n"
                f"Ribbon: Cyan=Intro · Blue=Groove · Purple=Breakdown · Amber=Buildup · Red=Drop · Green=Outro"
            )
        else:
            self.setToolTip("Click or drag anywhere to seek")
        self.update()

    def set_preview_waveform(self, overview_rgb: Optional[np.ndarray], duration_sec: float) -> None:
        if self.analysis is not None:
            return
        self._preview_overview = overview_rgb
        self.duration_sec = duration_sec
        self._cache_pixmap = None
        self._last_sig = None
        self.update()

    def update_state(self, pos_sec: float, hot_cues: Dict[int, CuePoint], cue_sec: float = 0.0) -> None:
        w = max(1, self.width())
        px = min(w - 1, max(0, int((pos_sec / self.duration_sec) * w))) if self.duration_sec > 1e-6 else 0
        cue_sig = tuple((k, round(v.time_sec, 1), v.color) for k, v in sorted(hot_cues.items()))
        sig = (px, round(cue_sec, 1), cue_sig)
        if sig == self._last_sig:
            return
        self._last_sig = sig
        self.position_sec = pos_sec
        self.hot_cues = hot_cues
        self.cue_sec = cue_sec
        self.update()

    def resizeEvent(self, event) -> None:
        self._cache_pixmap = None
        super().resizeEvent(event)

    def _rebuild_cache(self, w: int, h: int, dpr: float) -> None:
        pw = max(4, int(round(w * dpr)))
        ph = max(4, int(round(h * dpr)))
        img_buf = np.empty((ph, pw, 4), dtype=np.uint8)
        img_buf[:, :, 0] = 19  # #0A0D13
        img_buf[:, :, 1] = 13
        img_buf[:, :, 2] = 10
        img_buf[:, :, 3] = 255

        an = self.analysis
        wf = an.overview_rgb if (an is not None and an.overview_rgb is not None and len(an.overview_rgb) > 0) else self._preview_overview
        if wf is not None and len(wf) > 0 and pw > 4:
            n_bins = len(wf)
            xs = np.arange(1, pw - 1)
            bins = np.clip(((xs / float(pw)) * n_bins).astype(np.int64), 0, n_bins - 1)
            cols = np.clip(np.nan_to_num(wf[bins], nan=0.0, posinf=1.0, neginf=0.0), 0.0, 1.0)
            amps = np.maximum(cols[:, 0], np.maximum(cols[:, 1] * 0.9, cols[:, 2] * 0.85))
            bar_h = np.clip((amps ** 0.85) * (ph - 5), 1.0, ph - 4).astype(np.int32)
            bgr = _rgb_colors_vectorized(cols)

            y_from_bottom = (ph - 3) - np.arange(ph, dtype=np.int32)[:, None]
            mask = (y_from_bottom >= 0) & (y_from_bottom < bar_h[None, :])
            sub = img_buf[:, xs, :3]
            sub[mask] = np.broadcast_to(bgr[None, :, :], (ph, len(xs), 3))[mask]
            img_buf[:, xs, :3] = sub

        qimg = QImage(img_buf.data, pw, ph, pw * 4, QImage.Format.Format_RGB32).copy()
        qimg.setDevicePixelRatio(dpr)
        pm = QPixmap.fromImage(qimg)
        pm.setDevicePixelRatio(dpr)
        if an is not None and self.duration_sec > 1e-6:
            qp = QPainter(pm)
            # Top 3px Musical Landscape phrase ribbon (Intro / Groove / Breakdown / Buildup / Drop / Outro)
            if an.sections:
                for sec in an.sections:
                    sx1 = max(1.0, (sec.start_sec / self.duration_sec) * w)
                    sx2 = min(float(w - 1), (sec.end_sec / self.duration_sec) * w)
                    if sx2 > sx1:
                        col = _SECTION_COLORS.get(sec.label, QColor(100, 116, 139, 140))
                        qp.fillRect(QRectF(sx1, 1.0, sx2 - sx1, 3.0), col)
            mi_x = min(w - 1, max(0, int((an.mix_in_sec / self.duration_sec) * w)))
            mo_x = min(w - 1, max(0, int((an.mix_out_sec / self.duration_sec) * w)))
            qp.setPen(QPen(QColor(0, 230, 118, 175), 1.5, Qt.PenStyle.DashLine))
            qp.drawLine(mi_x, 1, mi_x, h - 1)
            qp.setPen(QPen(QColor(255, 61, 87, 175), 1.5, Qt.PenStyle.DashLine))
            qp.drawLine(mo_x, 1, mo_x, h - 1)
            qp.end()
        self._cache_pixmap = pm
        self._cache_size = (w, h, round(dpr, 2))

    def _seek_from_x(self, x: float) -> None:
        if self.duration_sec > 1e-6 and self.width() > 0:
            frac = max(0.0, min(1.0, x / float(self.width())))
            self.seekRequested.emit(frac * self.duration_sec)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._seek_from_x(event.position().x())
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & Qt.MouseButton.LeftButton:
            self._seek_from_x(event.position().x())
            event.accept()

    def paintEvent(self, _event) -> None:
        w = self.width()
        h = self.height()
        if w < 4 or h < 4:
            return
        dpr = max(1.0, float(self.devicePixelRatioF()))
        if self._cache_pixmap is None or self._cache_size != (w, h, round(dpr, 2)):
            self._rebuild_cache(w, h, dpr)

        p = QPainter(self)
        if self._cache_pixmap is not None:
            p.drawPixmap(
                QRectF(0.0, 0.0, float(w), float(h)),
                self._cache_pixmap,
                QRectF(0.0, 0.0, float(self._cache_pixmap.width()), float(self._cache_pixmap.height())),
            )

        if self.duration_sec > 1e-6:
            # Main CUE marker
            mcx = min(w - 1, max(0, int((self.cue_sec / self.duration_sec) * w)))
            p.setPen(QPen(QColor("#FFFFFF"), 1.2, Qt.PenStyle.DotLine))
            p.drawLine(mcx, 1, mcx, h - 1)

            # Hot cues
            for cue in self.hot_cues.values():
                cx = min(w - 1, max(0, int((cue.time_sec / self.duration_sec) * w)))
                p.setPen(QPen(QColor(cue.color), 1.5))
                p.drawLine(cx, 1, cx, h - 1)

            # Progress tint & playhead (clamped inside viewport so EOF stays visible!)
            px = min(w - 1, max(0, int((self.position_sec / self.duration_sec) * w)))
            p.fillRect(0, 0, px, h, QColor(255, 255, 255, 22))
            p.setPen(QPen(QColor("#FFFFFF"), 2.0))
            p.drawLine(px, 0, px, h)

        p.setPen(QPen(QColor("#1E2636"), 1))
        p.drawRect(0, 0, w - 1, h - 1)
