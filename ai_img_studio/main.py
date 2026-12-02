"""Application entry point for AI Image Enhancer Studio."""

from __future__ import annotations

import logging
import sys
import traceback
from pathlib import Path

# Ensure workspace root is importable when running `python ai_img_studio/main.py` directly
_PACKAGE_DIR = Path(__file__).resolve().parent
_WORKSPACE_ROOT = _PACKAGE_DIR.parent
if str(_WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(_WORKSPACE_ROOT))

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from ai_img_studio.config.app_config import APP_NAME, get_logs_dir
from ai_img_studio.ui.main_window import MainWindow

_DARK_STYLESHEET = """
QMainWindow, QWidget {
    background-color: #1e2024;
    color: #e6e8ec;
    font-family: "Microsoft JhengHei UI", "Segoe UI", sans-serif;
    font-size: 12px;
}
QGroupBox {
    border: 1px solid #353942;
    border-radius: 6px;
    margin-top: 10px;
    padding-top: 10px;
    font-weight: bold;
}
QGroupBox::title {
    subcontrol-origin: margin;
    left: 10px;
    padding: 0 4px;
    color: #9ecbff;
}
QPushButton, QToolButton {
    background-color: #2c313a;
    border: 1px solid #3e4451;
    border-radius: 4px;
    padding: 4px 10px;
}
QPushButton:hover, QToolButton:hover {
    background-color: #373d49;
}
QPushButton:checked {
    background-color: #1f6feb;
    border-color: #388bfd;
    color: #ffffff;
}
QPushButton:disabled {
    background-color: #25282e;
    color: #6b7280;
}
QLineEdit, QPlainTextEdit, QSpinBox, QComboBox, QListWidget, QTableWidget {
    background-color: #16181c;
    border: 1px solid #353942;
    border-radius: 4px;
    padding: 3px 6px;
    selection-background-color: #1f6feb;
}
QHeaderView::section {
    background-color: #252932;
    color: #c9d1d9;
    padding: 4px 6px;
    border: 1px solid #353942;
    font-weight: bold;
}
QTabWidget::pane {
    border: 1px solid #353942;
    border-radius: 4px;
    background-color: #1e2024;
}
QTabBar::tab {
    background-color: #252932;
    color: #9ba3b0;
    padding: 6px 12px;
    border: 1px solid #353942;
    border-bottom: none;
    border-top-left-radius: 4px;
    border-top-right-radius: 4px;
    margin-right: 2px;
}
QTabBar::tab:selected {
    background-color: #1f6feb;
    color: #ffffff;
    font-weight: bold;
}
QProgressBar {
    border: 1px solid #353942;
    border-radius: 4px;
    text-align: center;
    background-color: #16181c;
}
QProgressBar::chunk {
    background-color: #1f6feb;
}
"""


def _configure_logging() -> Path:
    logs_dir = get_logs_dir()
    app_log = logs_dir / "app.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(app_log, encoding="utf-8"),
            logging.StreamHandler(sys.stdout),
        ],
    )
    return logs_dir / "error.log"


def _install_excepthook(error_log_path: Path) -> None:
    def _handle_exception(exc_type, exc_value, exc_tb) -> None:
        if issubclass(exc_type, KeyboardInterrupt):
            sys.__excepthook__(exc_type, exc_value, exc_tb)
            return
        tb_text = "".join(traceback.format_exception(exc_type, exc_value, exc_tb))
        logging.critical("Unhandled exception:\n%s", tb_text)
        try:
            error_log_path.parent.mkdir(parents=True, exist_ok=True)
            with open(error_log_path, "a", encoding="utf-8") as fh:
                fh.write("=" * 60 + "\n")
                fh.write(tb_text + "\n")
        except OSError:
            pass

        app = QApplication.instance()
        if app is not None:
            QMessageBox.critical(
                None,
                f"{APP_NAME} — 發生未預期錯誤",
                f"程式發生未預期錯誤：{exc_value}\n\n完整錯誤紀錄已寫入：\n{error_log_path}",
            )

    sys.excepthook = _handle_exception


def main() -> int:
    error_log_path = _configure_logging()
    _install_excepthook(error_log_path)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyleSheet(_DARK_STYLESHEET)

    window = MainWindow()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
