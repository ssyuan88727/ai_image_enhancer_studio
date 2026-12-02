"""Windows system font scanner and selector widget."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

from PIL import ImageFont
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QComboBox, QHBoxLayout, QWidget

_FONT_EXTENSIONS = {".ttf", ".otf", ".ttc"}
_CACHED_FONTS: List[Tuple[str, str]] | None = None


def scan_windows_fonts(force_refresh: bool = False) -> List[Tuple[str, str]]:
    """Scan `C:\\Windows\\Fonts` and user fonts folder, returning sorted `(display_name, path)` pairs."""
    global _CACHED_FONTS
    if _CACHED_FONTS is not None and not force_refresh:
        return list(_CACHED_FONTS)

    font_dirs = [Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts"]
    local_app = os.environ.get("LOCALAPPDATA")
    if local_app:
        user_fonts = Path(local_app) / "Microsoft" / "Windows" / "Fonts"
        if user_fonts.is_dir():
            font_dirs.append(user_fonts)

    seen_names: dict[str, str] = {}
    for folder in font_dirs:
        if not folder.is_dir():
            continue
        for entry in folder.iterdir():
            if not entry.is_file() or entry.suffix.lower() not in _FONT_EXTENSIONS:
                continue
            display = entry.stem
            try:
                fnt = ImageFont.truetype(str(entry), size=16)
                family, style = fnt.getname()
                if family:
                    display = f"{family} ({style})" if style and style.lower() != "regular" else family
            except Exception:
                pass
            if display not in seen_names:
                seen_names[display] = str(entry)

    result = sorted(seen_names.items(), key=lambda item: item[0].lower())
    _CACHED_FONTS = result
    return list(result)


class FontPickerWidget(QWidget):
    """Dropdown selector populated from installed Windows fonts."""

    fontChanged = Signal(str, str)  # (font_family, font_path)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)

        self.combo = QComboBox(self)
        self.combo.setMaxVisibleItems(18)
        self.combo.setMinimumWidth(160)
        layout.addWidget(self.combo)

        self._populate()
        self.combo.currentIndexChanged.connect(self._on_index_changed)

    def _populate(self) -> None:
        self.combo.blockSignals(True)
        self.combo.clear()
        self.combo.addItem("系統預設字型（自動）", "")
        for display, path in scan_windows_fonts():
            self.combo.addItem(display, path)
        self.combo.blockSignals(False)

    def _on_index_changed(self, idx: int) -> None:
        family = self.combo.itemText(idx) if idx > 0 else ""
        path = str(self.combo.itemData(idx) or "")
        self.fontChanged.emit(family, path)

    def selected_font(self) -> Tuple[str, str]:
        idx = self.combo.currentIndex()
        if idx <= 0:
            return ("", "")
        return (self.combo.itemText(idx), str(self.combo.itemData(idx) or ""))

    def set_selected_font(self, font_family: str, font_path: str) -> None:
        self.combo.blockSignals(True)
        matched = 0
        if font_path:
            for i in range(1, self.combo.count()):
                if str(self.combo.itemData(i) or "").lower() == font_path.lower():
                    matched = i
                    break
        if matched == 0 and font_family:
            for i in range(1, self.combo.count()):
                if self.combo.itemText(i).lower() == font_family.lower():
                    matched = i
                    break
        self.combo.setCurrentIndex(matched)
        self.combo.blockSignals(False)
