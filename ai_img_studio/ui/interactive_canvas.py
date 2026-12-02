"""Interactive QGraphicsView canvas with zoom/pan, mask painting layer, and Before/After split view."""

from __future__ import annotations

from collections import deque
from typing import Deque

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QImage,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

MASK_OVERLAY_COLOR = QColor(255, 45, 45, 130)


def numpy_rgb_to_qpixmap(img_rgb: np.ndarray) -> QPixmap:
    """Convert an HxWx3 RGB uint8 numpy array to a QPixmap safely."""
    arr = np.ascontiguousarray(img_rgb[:, :, :3], dtype=np.uint8)
    h, w, _ = arr.shape
    qimg = QImage(arr.data, w, h, w * 3, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg)


def binary_mask_to_qimage(mask: np.ndarray) -> QImage:
    """Convert an HxW binary mask (0/255) into a semi-transparent red ARGB32 QImage."""
    h, w = mask.shape[:2]
    rgba = np.zeros((h, w, 4), dtype=np.uint8)
    active = mask > 127
    rgba[active] = (255, 45, 45, 130)
    rgba = np.ascontiguousarray(rgba)
    return QImage(rgba.data, w, h, w * 4, QImage.Format.Format_RGBA8888).copy()


def qimage_mask_to_binary(qimg: QImage) -> np.ndarray:
    """Extract an HxW binary uint8 mask (0/255) from the alpha channel of the mask QImage."""
    conv = qimg.convertToFormat(QImage.Format.Format_RGBA8888)
    w, h = conv.width(), conv.height()
    ptr = conv.constBits()
    arr = np.frombuffer(ptr, dtype=np.uint8).reshape((h, w, 4))
    return ((arr[:, :, 3] > 20).astype(np.uint8)) * 255


class InteractiveCanvas(QGraphicsView):
    """High-performance image canvas with zoom/pan, brush/eraser mask layer, and Before/After slider."""

    maskChanged = Signal()
    zoomChanged = Signal(float)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)

        self.setRenderHints(
            QPainter.RenderHint.Antialiasing
            | QPainter.RenderHint.SmoothPixmapTransform
        )
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setBackgroundBrush(QBrush(QColor(30, 32, 36)))
        self.setMouseTracking(True)

        self._base_item = QGraphicsPixmapItem()
        self._mask_item = QGraphicsPixmapItem()
        self._mask_item.setZValue(10)

        self._cursor_ring = QGraphicsEllipseItem()
        self._cursor_ring.setZValue(20)
        pen = QPen(QColor(255, 255, 255, 210), 1.5, Qt.PenStyle.DashLine)
        pen.setCosmetic(True)
        self._cursor_ring.setPen(pen)
        self._cursor_ring.setVisible(False)

        self._scene.addItem(self._base_item)
        self._scene.addItem(self._mask_item)
        self._scene.addItem(self._cursor_ring)

        # Image & Mask state
        self._img_w = 0
        self._img_h = 0
        self._before_pixmap: QPixmap | None = None
        self._after_pixmap: QPixmap | None = None
        self._mask_qimage: QImage | None = None
        self._undo_stack: Deque[QImage] = deque(maxlen=25)
        self._redo_stack: Deque[QImage] = deque(maxlen=25)

        # Tool state
        self._paint_enabled = True
        self._tool = "brush"  # "brush" | "eraser"
        self._brush_size = 30
        self._painting = False
        self._last_scene_pos: QPointF | None = None

        # Panning state
        self._panning = False
        self._space_held = False
        self._pan_start = QPoint()

        # Before/After compare state
        self._compare_mode = False
        self._split_ratio = 0.5
        self._dragging_split = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def set_images(
        self,
        after_rgb: np.ndarray,
        before_rgb: np.ndarray | None = None,
        reset_mask: bool = True,
        fit_view: bool = False,
    ) -> None:
        """Update displayed image(s) and optionally reset the mask layer."""
        h, w = after_rgb.shape[:2]
        size_changed = (w != self._img_w) or (h != self._img_h)
        self._img_w, self._img_h = w, h

        self._after_pixmap = numpy_rgb_to_qpixmap(after_rgb)
        if before_rgb is not None:
            self._before_pixmap = numpy_rgb_to_qpixmap(before_rgb)
        elif self._before_pixmap is None or size_changed:
            self._before_pixmap = self._after_pixmap

        self._base_item.setPixmap(self._after_pixmap)
        self._scene.setSceneRect(QRectF(0, 0, w, h))

        if reset_mask or self._mask_qimage is None or size_changed:
            self._mask_qimage = QImage(w, h, QImage.Format.Format_RGBA8888)
            self._mask_qimage.fill(Qt.GlobalColor.transparent)
            self._undo_stack.clear()
            self._redo_stack.clear()
            self._refresh_mask_pixmap()

        if fit_view or size_changed:
            self.fit_to_view()
        self.viewport().update()

    def clear_canvas(self) -> None:
        self._img_w = 0
        self._img_h = 0
        self._before_pixmap = None
        self._after_pixmap = None
        self._mask_qimage = None
        self._base_item.setPixmap(QPixmap())
        self._mask_item.setPixmap(QPixmap())
        self._cursor_ring.setVisible(False)
        self._undo_stack.clear()
        self._redo_stack.clear()
        self.viewport().update()

    def set_mask(self, binary_mask: np.ndarray) -> None:
        """Replace mask layer with a binary uint8 (0/255) numpy array."""
        if self._img_w == 0 or self._img_h == 0:
            return
        self._push_undo()
        self._mask_qimage = binary_mask_to_qimage(binary_mask)
        self._refresh_mask_pixmap()
        self.maskChanged.emit()

    def get_mask(self) -> np.ndarray | None:
        """Return current mask as HxW binary uint8 (0/255) numpy array."""
        if self._mask_qimage is None:
            return None
        return qimage_mask_to_binary(self._mask_qimage)

    def clear_mask(self) -> None:
        if self._mask_qimage is None:
            return
        self._push_undo()
        self._mask_qimage.fill(Qt.GlobalColor.transparent)
        self._refresh_mask_pixmap()
        self.maskChanged.emit()

    def undo_mask(self) -> None:
        if not self._undo_stack or self._mask_qimage is None:
            return
        self._redo_stack.append(self._mask_qimage.copy())
        self._mask_qimage = self._undo_stack.pop()
        self._refresh_mask_pixmap()
        self.maskChanged.emit()

    def redo_mask(self) -> None:
        if not self._redo_stack or self._mask_qimage is None:
            return
        self._undo_stack.append(self._mask_qimage.copy())
        self._mask_qimage = self._redo_stack.pop()
        self._refresh_mask_pixmap()
        self.maskChanged.emit()

    def set_tool(self, tool: str) -> None:
        self._tool = "eraser" if tool == "eraser" else "brush"

    def set_brush_size(self, diameter_px: int) -> None:
        self._brush_size = max(5, min(150, int(diameter_px)))
        self._update_cursor_ring(self._last_scene_pos)

    def set_paint_enabled(self, enabled: bool) -> None:
        self._paint_enabled = enabled
        self._mask_item.setVisible(enabled and not self._compare_mode)
        if not enabled:
            self._cursor_ring.setVisible(False)

    def set_compare_mode(self, enabled: bool) -> None:
        self._compare_mode = bool(enabled)
        self._mask_item.setVisible(self._paint_enabled and not self._compare_mode)
        if self._compare_mode:
            self._cursor_ring.setVisible(False)
        self.viewport().update()

    def fit_to_view(self) -> None:
        if self._img_w > 0 and self._img_h > 0:
            self.fitInView(self._scene.sceneRect(), Qt.AspectRatioMode.KeepAspectRatio)
            self.zoomChanged.emit(self.transform().m11())

    def reset_zoom(self) -> None:
        self.resetTransform()
        self.zoomChanged.emit(1.0)

    # ------------------------------------------------------------------
    # Internal Mask Painting Helpers
    # ------------------------------------------------------------------
    def _push_undo(self) -> None:
        if self._mask_qimage is not None:
            self._undo_stack.append(self._mask_qimage.copy())
            self._redo_stack.clear()

    def _refresh_mask_pixmap(self) -> None:
        if self._mask_qimage is not None:
            self._mask_item.setPixmap(QPixmap.fromImage(self._mask_qimage))

    def _paint_stroke(self, p1: QPointF, p2: QPointF) -> None:
        if self._mask_qimage is None:
            return
        painter = QPainter(self._mask_qimage)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
        if self._tool == "eraser":
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Clear)
            color = Qt.GlobalColor.transparent
        else:
            painter.setCompositionMode(QPainter.CompositionMode.CompositionMode_Source)
            color = MASK_OVERLAY_COLOR

        pen = QPen(
            color,
            self._brush_size,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        painter.setPen(pen)
        if p1 == p2:
            painter.drawPoint(p1)
        else:
            painter.drawLine(p1, p2)
        painter.end()
        self._refresh_mask_pixmap()

    def _update_cursor_ring(self, scene_pos: QPointF | None) -> None:
        if (
            scene_pos is None
            or not self._paint_enabled
            or self._compare_mode
            or self._img_w == 0
        ):
            self._cursor_ring.setVisible(False)
            return
        r = self._brush_size / 2.0
        self._cursor_ring.setRect(scene_pos.x() - r, scene_pos.y() - r, self._brush_size, self._brush_size)
        self._cursor_ring.setVisible(True)

    # ------------------------------------------------------------------
    # Qt Events
    # ------------------------------------------------------------------
    def wheelEvent(self, event: QWheelEvent) -> None:
        if self._img_w == 0:
            return
        factor = 1.15 if event.angleDelta().y() > 0 else 1.0 / 1.15
        cur_scale = self.transform().m11()
        new_scale = cur_scale * factor
        if 0.05 <= new_scale <= 20.0:
            self.scale(factor, factor)
            self.zoomChanged.emit(new_scale)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            self._space_held = True
            self.setCursor(Qt.CursorShape.OpenHandCursor)
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        if event.key() == Qt.Key.Key_Space:
            self._space_held = False
            if not self._panning:
                self.unsetCursor()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if self._img_w == 0:
            return

        if event.button() == Qt.MouseButton.MiddleButton or (
            event.button() == Qt.MouseButton.LeftButton and self._space_held
        ):
            self._panning = True
            self._pan_start = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
            return

        if self._compare_mode and event.button() == Qt.MouseButton.LeftButton:
            self._dragging_split = True
            self._update_split_from_x(event.pos().x())
            event.accept()
            return

        if self._paint_enabled and event.button() == Qt.MouseButton.LeftButton:
            scene_pos = self.mapToScene(event.pos())
            self._push_undo()
            self._painting = True
            self._last_scene_pos = scene_pos
            self._paint_stroke(scene_pos, scene_pos)
            event.accept()
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            delta = event.pos() - self._pan_start
            self._pan_start = event.pos()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - delta.y())
            event.accept()
            return

        if self._compare_mode:
            if self._dragging_split:
                self._update_split_from_x(event.pos().x())
            else:
                split_x = int(self.viewport().width() * self._split_ratio)
                if abs(event.pos().x() - split_x) <= 10:
                    self.setCursor(Qt.CursorShape.SplitHCursor)
                else:
                    self.unsetCursor()
            event.accept()
            return

        scene_pos = self.mapToScene(event.pos())
        self._update_cursor_ring(scene_pos)

        if self._painting and self._last_scene_pos is not None:
            self._paint_stroke(self._last_scene_pos, scene_pos)
            self._last_scene_pos = scene_pos
            event.accept()
            return

        self._last_scene_pos = scene_pos
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.CursorShape.OpenHandCursor if self._space_held else Qt.CursorShape.ArrowCursor)
            event.accept()
            return

        if self._dragging_split:
            self._dragging_split = False
            event.accept()
            return

        if self._painting:
            self._painting = False
            self.maskChanged.emit()
            event.accept()
            return

        super().mouseReleaseEvent(event)

    def leaveEvent(self, event) -> None:
        self._cursor_ring.setVisible(False)
        super().leaveEvent(event)

    def _update_split_from_x(self, viewport_x: int) -> None:
        vw = max(1, self.viewport().width())
        self._split_ratio = max(0.02, min(0.98, viewport_x / float(vw)))
        self.viewport().update()

    def paintEvent(self, event) -> None:
        super().paintEvent(event)
        if not self._compare_mode or self._before_pixmap is None or self._after_pixmap is None:
            return

        painter = QPainter(self.viewport())
        painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        vw = self.viewport().width()
        vh = self.viewport().height()
        split_x = int(round(vw * self._split_ratio))

        # Map scene image rect to viewport rect
        top_left = self.mapFromScene(QPointF(0, 0))
        bottom_right = self.mapFromScene(QPointF(self._img_w, self._img_h))
        target_rect = QRectF(top_left, bottom_right)

        # Draw Before image clipped to the left of split_x
        painter.save()
        painter.setClipRect(0, 0, split_x, vh)
        painter.drawPixmap(target_rect, self._before_pixmap, QRectF(self._before_pixmap.rect()))
        painter.restore()

        # Draw vertical divider line & handle
        painter.setPen(QPen(QColor(255, 255, 255, 230), 2))
        painter.drawLine(split_x, 0, split_x, vh)

        painter.setBrush(QBrush(QColor(40, 120, 255, 230)))
        painter.setPen(QPen(Qt.GlobalColor.white, 1.5))
        painter.drawEllipse(QPoint(split_x, vh // 2), 12, 12)

        # Badges
        painter.setPen(Qt.GlobalColor.white)
        painter.fillRect(12, 12, 68, 24, QColor(0, 0, 0, 150))
        painter.drawText(22, 29, "Before")
        painter.fillRect(vw - 74, 12, 62, 24, QColor(0, 0, 0, 150))
        painter.drawText(vw - 62, 29, "After")
        painter.end()
