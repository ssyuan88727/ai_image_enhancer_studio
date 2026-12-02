"""3x3 visual grid anchor selector widget for text watermark positioning."""

from __future__ import annotations

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QGridLayout, QPushButton, QWidget

_GRID_CELLS = [
    ("top_left", "↖", "左上", 0, 0),
    ("top_center", "↑", "中上", 0, 1),
    ("top_right", "↗", "右上", 0, 2),
    ("middle_left", "←", "左中", 1, 0),
    ("center", "●", "正中", 1, 1),
    ("middle_right", "→", "右中", 1, 2),
    ("bottom_left", "↙", "左下", 2, 0),
    ("bottom_center", "↓", "中下", 2, 1),
    ("bottom_right", "↘", "右下", 2, 2),
]


class GridSelectorWidget(QWidget):
    """3x3 mutually exclusive anchor selector emitting `positionChanged(str)`."""

    positionChanged = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._position = "bottom_right"
        self._buttons: dict[str, QPushButton] = {}
        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        layout = QGridLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        for key, symbol, tip, row, col in _GRID_CELLS:
            btn = QPushButton(symbol, self)
            btn.setCheckable(True)
            btn.setFixedSize(36, 30)
            btn.setToolTip(tip)
            btn.setProperty("gridPos", key)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_clicked(k))
            self._group.addButton(btn)
            self._buttons[key] = btn
            layout.addWidget(btn, row, col)

        self.set_position("bottom_right", emit_signal=False)

    def _on_clicked(self, pos: str) -> None:
        if pos != self._position:
            self._position = pos
            self.positionChanged.emit(pos)

    def position(self) -> str:
        return self._position

    def set_position(self, pos: str, emit_signal: bool = False) -> None:
        if pos not in self._buttons:
            pos = "bottom_right"
        self._position = pos
        self._buttons[pos].setChecked(True)
        if emit_signal:
            self.positionChanged.emit(pos)
