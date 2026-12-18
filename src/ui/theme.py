"""Traktor Pro inspired dark studio hardware QSS theme & WCAG-accessible color palette."""

COLORS = {
    "bg_root": "#0B0D12",
    "bg_panel": "#131720",
    "bg_card": "#1A202C",
    "bg_inset": "#0E1118",
    "border": "#273043",
    "border_bright": "#3A4760",
    "text_primary": "#EEF2F7",
    "text_secondary": "#A3B3C9",
    "text_muted": "#8B9BB4",
    "deck_a": "#00D4FF",
    "deck_b": "#FF9500",
    "green": "#00E676",
    "red": "#FF3D57",
    "purple": "#B36BFF",
    "yellow": "#FFEA00",
}

DARK_QSS = """
QMainWindow, QWidget {
    background-color: #0B0D12;
    color: #EEF2F7;
    font-family: "Segoe UI", "Inter", sans-serif;
    font-size: 12px;
}

QFrame#TopBar {
    background-color: #10141C;
    border-bottom: 1px solid #252E40;
}

QFrame#DeckPanelA {
    background-color: #131720;
    border: 1px solid #1E3342;
    border-top: 2px solid #00D4FF;
    border-radius: 6px;
}

QFrame#DeckPanelB {
    background-color: #131720;
    border: 1px solid #3D2D1B;
    border-top: 2px solid #FF9500;
    border-radius: 6px;
}

QFrame#MixerPanel {
    background-color: #11151E;
    border: 1px solid #273043;
    border-top: 2px solid #64748B;
    border-radius: 6px;
}

QFrame#MixerPanel[aiActive="mix"] {
    border: 1px solid #7C4DFF;
    border-top: 2px solid #B36BFF;
}

QFrame#BottomCard {
    background-color: #131720;
    border: 1px solid #252E40;
    border-radius: 6px;
}

QFrame#SubBox {
    background-color: #0E1118;
    border: 1px solid #222B3B;
    border-radius: 4px;
}

QLabel#SectionTitle {
    color: #A3B3C9;
    font-size: 10px;
    font-weight: 700;
    letter-spacing: 1px;
}

QLabel#DeckTitleA {
    color: #00D4FF;
    font-size: 13px;
    font-weight: 800;
}

QLabel#DeckTitleB {
    color: #FF9500;
    font-size: 13px;
    font-weight: 800;
}

QLabel#ReadoutMono {
    font-family: "Consolas", "Cascadia Mono", monospace;
    color: #EEF2F7;
    background-color: #0A0C10;
    border: 1px solid #232C3D;
    border-radius: 4px;
    padding: 2px 6px;
}

QLabel#AIBadge {
    font-size: 9px;
    font-weight: 800;
    color: #A3B3C9;
    background: #0E1118;
    border: 1px solid #252E40;
    border-radius: 3px;
    padding: 2px 4px;
}

QLabel#AIBadge[aiState="ai"] {
    color: #A7FFDA;
    background: #16302A;
    border: 1px solid #00E676;
}

QLabel#AIBadge[aiState="mix"] {
    color: #FFFFFF;
    background: #7C4DFF;
    border: 1px solid #C4A6FF;
}

QLabel#ClipLed {
    font-size: 8px;
    font-weight: 800;
    color: #64748B;
    background: #161A24;
    border: 1px solid #273043;
    border-radius: 2px;
    padding: 1px 2px;
}

QLabel#ClipLed[clipping="true"] {
    color: #FFFFFF;
    background: #FF3D57;
    border: 1px solid #FF8093;
}

QPushButton {
    background-color: #1C2331;
    color: #DCE4F0;
    border: 1px solid #2F3B52;
    border-radius: 4px;
    padding: 4px 8px;
    font-weight: 600;
}

QPushButton:hover {
    background-color: #263044;
    border-color: #465775;
}

QPushButton:focus {
    border-color: #00D4FF;
}

QPushButton:pressed {
    background-color: #141A24;
}

QPushButton:checked {
    background-color: #00A8CC;
    color: #071017;
    border-color: #00D4FF;
}

QPushButton#PlayBtn {
    font-size: 11px;
    font-weight: 800;
    padding: 5px 8px;
}

QPushButton#PlayBtn:checked {
    background-color: #00E676;
    color: #041A0D;
    border-color: #5BFFAE;
}

QPushButton#CueBtn {
    font-weight: 800;
    padding: 5px 8px;
}

QPushButton#CueBtn:hover {
    border-color: #FF9500;
    color: #FF9500;
}

QPushButton#KillBtn {
    font-size: 10px;
    font-weight: 800;
    padding: 2px 3px;
    min-width: 22px;
    max-width: 26px;
}

QPushButton#KillBtn:checked {
    background-color: #FF3D57;
    color: #FFFFFF;
    border-color: #FF6B81;
}

QPushButton#RecBtn:checked {
    background-color: #FF3D57;
    color: #FFFFFF;
    border-color: #FF758F;
}

QPushButton#AutoMixBtn {
    background-color: #221A38;
    border: 1px solid #7C4DFF;
    color: #E5D4FF;
    font-weight: 800;
    padding: 5px 12px;
}

QPushButton#AutoMixBtn:checked {
    background-color: #7C4DFF;
    color: #FFFFFF;
    border-color: #C4A6FF;
}

QPushButton#MixNowBtn {
    background-color: #16302A;
    border: 1px solid #00E676;
    color: #A7FFDA;
    font-weight: 800;
    padding: 5px 10px;
}

QPushButton#MixNowBtn:hover {
    background-color: #1F473D;
}

QPushButton#AudioErrBtn {
    background-color: #4A121C;
    border: 1px solid #FF3D57;
    color: #FFD6DC;
    font-weight: 700;
    padding: 3px 8px;
}

QComboBox, QLineEdit, QSpinBox {
    background-color: #0E1118;
    color: #EEF2F7;
    border: 1px solid #2B3548;
    border-radius: 4px;
    padding: 3px 7px;
}

QComboBox:hover, QLineEdit:hover {
    border-color: #425475;
}

QComboBox:focus, QLineEdit:focus {
    border-color: #00D4FF;
}

QComboBox::drop-down {
    border: none;
    width: 18px;
}

QSlider::groove:vertical {
    background: #0A0C10;
    border: 1px solid #232C3D;
    width: 8px;
    border-radius: 4px;
}

QSlider::handle:vertical {
    background: qlineargradient(x1:0, y1:0, x2:0, y2:1, stop:0 #64748B, stop:0.5 #CBD5E1, stop:1 #475569);
    border: 1px solid #0F172A;
    height: 16px;
    margin: 0 -7px;
    border-radius: 3px;
}

QSlider::groove:horizontal {
    background: #0A0C10;
    border: 1px solid #2A3447;
    height: 10px;
    border-radius: 5px;
}

QSlider::handle:horizontal {
    background: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #475569, stop:0.5 #F1F5F9, stop:1 #475569);
    border: 1px solid #0F172A;
    width: 22px;
    margin: -7px 0;
    border-radius: 3px;
}

QTableWidget, QListWidget, QTextEdit {
    background-color: #0E1118;
    alternate-background-color: #121620;
    color: #E2E8F0;
    border: 1px solid #222B3B;
    border-radius: 4px;
    gridline-color: #1B2230;
    selection-background-color: #1E3A5F;
    selection-color: #FFFFFF;
}

QTableWidget:focus, QListWidget:focus {
    border-color: #00D4FF;
}

QHeaderView::section {
    background-color: #161C28;
    color: #A3B3C9;
    border: none;
    border-right: 1px solid #252E40;
    border-bottom: 1px solid #252E40;
    padding: 4px 6px;
    font-size: 11px;
    font-weight: 700;
}

QScrollBar:vertical {
    background: #0E1118;
    width: 10px;
}

QScrollBar::handle:vertical {
    background: #2C364A;
    border-radius: 5px;
    min-height: 24px;
}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}

QSplitter::handle {
    background-color: #1E2636;
}

QTabWidget::pane {
    border: 1px solid #252E40;
    border-radius: 6px;
    background-color: #131720;
}

QTabBar::tab {
    background-color: #0E1118;
    color: #A3B3C9;
    border: 1px solid #252E40;
    border-bottom: none;
    border-top-left-radius: 5px;
    border-top-right-radius: 5px;
    padding: 4px 12px;
    font-size: 11px;
    font-weight: 700;
    margin-right: 2px;
}

QTabBar::tab:selected {
    background-color: #131720;
    color: #00D4FF;
    border-top: 2px solid #00D4FF;
}

QTabBar::tab:hover:!selected {
    background-color: #1A202C;
    color: #EEF2F7;
}
"""
