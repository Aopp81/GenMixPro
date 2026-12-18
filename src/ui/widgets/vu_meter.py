"""Dirty-checked Stereo LED Peak VU Meter with pre-allocated QColor palette."""

from __future__ import annotations

import math
from PyQt6.QtCore import QRectF
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import QWidget


class StereoVUMeter(QWidget):
    """Vertical stereo segmented LED VU meter (zero idle repaints, pre-allocated colors)."""

    _BG = QColor("#090B10")
    _GREEN_ON = QColor("#00E676")
    _GREEN_OFF = QColor("#11281E")
    _YELLOW_ON = QColor("#FFEA00")
    _YELLOW_OFF = QColor("#2D2A14")
    _RED_ON = QColor("#FF3D57")
    _RED_OFF = QColor("#2D1419")
    _SEGS = 18

    def __init__(self, width: int = 20, height: int = 110, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._l = 0.0
        self._r = 0.0
        self._peak_l = 0.0
        self._peak_r = 0.0
        self._last_state: tuple[int, int, int, int] = (-1, -1, -1, -1)
        self.setFixedWidth(width)
        self.setMinimumHeight(height)

    def set_levels(self, left: float, right: float) -> None:
        def _to_meter(v: float) -> float:
            if not math.isfinite(v) or v <= 1e-4:
                return 0.0
            db = 20.0 * math.log10(min(1.25, v))
            return max(0.0, min(1.0, (db + 42.0) / 44.0))

        ml = _to_meter(left)
        mr = _to_meter(right)
        self._l = ml
        self._r = mr
        self._peak_l = max(ml, max(0.0, self._peak_l - 0.015))
        self._peak_r = max(mr, max(0.0, self._peak_r - 0.015))

        state = (
            int(round(self._l * self._SEGS)),
            int(round(self._r * self._SEGS)),
            int(round(self._peak_l * self._SEGS)) if self._peak_l > 0.05 else 0,
            int(round(self._peak_r * self._SEGS)) if self._peak_r > 0.05 else 0,
        )
        if state != self._last_state:
            self._last_state = state
            self.update()

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        w = self.width()
        h = self.height()
        p.fillRect(0, 0, w, h, self._BG)

        segs = self._SEGS
        gap = 1 if h < 80 else 2
        seg_h = max(1.0, (h - (segs + 1) * gap) / float(segs))
        col_w = max(3.0, (w - 6) * 0.5)

        lit_l, lit_r, pk_l, pk_r = self._last_state if self._last_state[0] >= 0 else (0, 0, 0, 0)

        for ch_idx, (lit, pk) in enumerate([(lit_l, pk_l - 1), (lit_r, pk_r - 1)]):
            x = 2.0 + ch_idx * (col_w + 2.0)
            for s in range(segs):
                y = h - gap - (s + 1) * seg_h - s * gap
                frac = (s + 1) / float(segs)
                is_on = (s < lit) or (s == pk and pk >= 0)
                if frac > 0.86:
                    col = self._RED_ON if is_on else self._RED_OFF
                elif frac > 0.68:
                    col = self._YELLOW_ON if is_on else self._YELLOW_OFF
                else:
                    col = self._GREEN_ON if is_on else self._GREEN_OFF
                p.fillRect(QRectF(x, y, col_w, seg_h), col)
