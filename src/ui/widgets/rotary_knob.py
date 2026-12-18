"""High-DPI Rotary DJ Knob with live value readout, Shift fine control, keyboard support & reset."""

from __future__ import annotations

import math
from typing import Callable, Optional
from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PyQt6.QtWidgets import QToolTip, QWidget


class RotaryKnob(QWidget):
    """Pro hardware-style rotary knob with formatted value readout on drag/hover."""

    valueChanged = pyqtSignal(float)

    def __init__(
        self,
        label: str = "",
        min_val: float = -1.0,
        max_val: float = 1.0,
        default_val: float = 0.0,
        bipolar: bool = True,
        accent_color: str = "#00D4FF",
        size: int = 40,
        formatter: Optional[Callable[[float], str]] = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.label = label
        self.min_val = min_val
        self.max_val = max_val
        self.default_val = default_val
        self.bipolar = bipolar
        self.accent_color = QColor(accent_color)
        self.formatter = formatter
        self._value = default_val
        self._raw_value = default_val
        self._dragging = False
        self._hovered = False
        self._last_y = 0.0

        self._knob_size = size
        self.setFixedSize(size + 16, size + (18 if label else 6))
        self.setCursor(Qt.CursorShape.SizeVerCursor)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._update_tooltip()

    def set_label(self, label: str, formatter: Optional[Callable[[float], str]] = None) -> None:
        self.label = label
        if formatter is not None:
            self.formatter = formatter
        self._update_tooltip()
        self.update()

    def formatted_value(self) -> str:
        if self.formatter is not None:
            return self.formatter(self._value)
        if self.bipolar:
            return f"{self._value:+.2f}"
        return f"{int(round(self._value * 100))}%"

    def _update_tooltip(self) -> None:
        val_str = self.formatted_value()
        self.setToolTip(
            f"{self.label}: {val_str}\nDrag vertically · Shift+Drag fine · Double-click/Right-click reset"
        )

    def value(self) -> float:
        return self._value

    def set_value(self, val: float, emit: bool = True) -> None:
        clamped = max(self.min_val, min(self.max_val, float(val)))
        if abs(clamped - self._value) > 1e-4:
            self._value = clamped
            self._update_tooltip()
            self.update()
            if emit:
                self.valueChanged.emit(self._value)

    def set_value_silent(self, val: float) -> None:
        if self._dragging:
            return
        self.set_value(val, emit=False)

    def _norm(self) -> float:
        span = self.max_val - self.min_val
        if span <= 1e-9:
            return 0.0
        return (self._value - self.min_val) / span

    def enterEvent(self, event) -> None:
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event) -> None:
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._raw_value = self._value
            self._last_y = event.position().y()
            self.setFocus()
            event.accept()
        elif event.button() == Qt.MouseButton.RightButton:
            self._raw_value = self.default_val
            self.set_value(self.default_val, emit=True)
            event.accept()

    def mouseMoveEvent(self, event) -> None:
        if self._dragging:
            dy = self._last_y - event.position().y()
            self._last_y = event.position().y()
            span = self.max_val - self.min_val
            fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
            sens = 0.002 if fine else 0.0065
            self._raw_value = max(self.min_val, min(self.max_val, self._raw_value + dy * span * sens))
            new_val = self._raw_value
            if self.bipolar and not fine and abs(new_val - self.default_val) < span * 0.015:
                new_val = self.default_val
            self.set_value(new_val, emit=True)
            QToolTip.showText(event.globalPosition().toPoint(), f"{self.label}: {self.formatted_value()}", self)
            event.accept()

    def mouseReleaseEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self.update()
            event.accept()

    def mouseDoubleClickEvent(self, event) -> None:
        self._raw_value = self.default_val
        self.set_value(self.default_val, emit=True)
        event.accept()

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y() / 120.0
        span = self.max_val - self.min_val
        fine = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        step = 0.015 if fine else 0.05
        prev = self._value
        new_val = prev + delta * span * step
        # Only snap to center when crossing into center from outside (never trap Shift+Wheel at center!)
        if self.bipolar and not fine and abs(prev - self.default_val) >= span * 0.02 and abs(new_val - self.default_val) < span * 0.02:
            new_val = self.default_val
        self._raw_value = max(self.min_val, min(self.max_val, new_val))
        self.set_value(new_val, emit=True)
        event.accept()

    def keyPressEvent(self, event) -> None:
        span = self.max_val - self.min_val
        step = span * (0.015 if (event.modifiers() & Qt.KeyboardModifier.ShiftModifier) else 0.05)
        k = event.key()
        if k in (Qt.Key.Key_Up, Qt.Key.Key_Right):
            self.set_value(self._value + step, emit=True)
        elif k in (Qt.Key.Key_Down, Qt.Key.Key_Left):
            self.set_value(self._value - step, emit=True)
        elif k == Qt.Key.Key_Home:
            self.set_value(self.default_val, emit=True)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)

        w = self.width()
        ks = self._knob_size
        cx = w * 0.5
        cy = ks * 0.5 + 3
        radius = ks * 0.41

        arc_rect = QRectF(cx - radius - 3, cy - radius - 3, (radius + 3) * 2, (radius + 3) * 2)

        # Subtle focus ring
        if self.hasFocus():
            p.setPen(QPen(QColor(0, 212, 255, 130), 1.0))
            p.drawRoundedRect(1, 1, w - 2, self.height() - 2, 4, 4)

        # Track arc background
        p.setPen(QPen(QColor("#242D3E"), 3.0, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(arc_rect, int(225 * 16), int(-270 * 16))

        # Active glowing arc
        norm = self._norm()
        p.setPen(QPen(self.accent_color, 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        if self.bipolar:
            angle_span = (0.5 - norm) * 270.0
            if abs(angle_span) > 0.5:
                p.drawArc(arc_rect, int(90 * 16), int(angle_span * 16))
        else:
            angle_span = -norm * 270.0
            if abs(angle_span) > 0.5:
                p.drawArc(arc_rect, int(225 * 16), int(angle_span * 16))

        # Metallic knob body
        grad = QRadialGradient(QPointF(cx - radius * 0.25, cy - radius * 0.25), radius * 1.4)
        grad.setColorAt(0.0, QColor("#3C475C") if self._hovered else QColor("#353F52"))
        grad.setColorAt(0.65, QColor("#1D2330"))
        grad.setColorAt(1.0, QColor("#0F131B"))
        p.setBrush(grad)
        p.setPen(QPen(QColor("#090B0F"), 1.2))
        p.drawEllipse(QPointF(cx, cy), radius, radius)

        # Pointer indicator line
        deg = 225.0 - norm * 270.0
        rad = math.radians(deg)
        x1 = cx + math.cos(rad) * (radius * 0.28)
        y1 = cy - math.sin(rad) * (radius * 0.28)
        x2 = cx + math.cos(rad) * (radius * 0.85)
        y2 = cy - math.sin(rad) * (radius * 0.85)
        ptr_color = self.accent_color if (abs(self._value - self.default_val) > 0.02 or not self.bipolar) else QColor("#E2E8F0")
        p.setPen(QPen(ptr_color, 2.1, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawLine(QPointF(x1, y1), QPointF(x2, y2))

        # Bottom label (swaps smoothly to live formatted value while dragging or hovering!)
        if self.label:
            show_val = self._dragging or self._hovered
            txt = self.formatted_value() if show_val else self.label
            p.setPen(self.accent_color if self._dragging else QColor("#CBD5E1" if self._hovered else "#A3B3C9"))
            f = QFont("Consolas" if show_val else "Segoe UI", 8)
            f.setBold(True)
            p.setFont(f)
            p.drawText(QRectF(0, ks + 1, w, 15), Qt.AlignmentFlag.AlignCenter, txt)
