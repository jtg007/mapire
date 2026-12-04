"""Shared Qt cartographic vector overlays for Main Topo view and Minimap Topo view.

Keeping sector grids, peak spot heights, contour elevation numbers, the
elevation colorbar legend, and the dynamic HU scale bar in one module ensures
the Main ``Topo`` viewport and the sidebar ``Minimap`` ``Topo`` tab share the
exact same visual language across Windows and Linux.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QBrush, QColor, QFont, QLinearGradient, QPainter, QPainterPath, QPen, QPolygonF

from source.minimap_overview import overview_sector_grid

from .topo_map import (
    TOPO_CLIFF_SWATCH_RGB,
    TopoRenderResult,
    choose_scale_bar_hu,
    topo_land_color_rgb,
    topo_water_color_rgb,
)


def _scaled_font(base: QFont, point_size: float, weight: QFont.Weight = QFont.Weight.Normal) -> QFont:
    font = QFont(base)
    font.setPointSizeF(point_size)
    font.setWeight(weight)
    return font


def _draw_halo_text(
    painter: QPainter,
    rect: QRectF,
    text: str,
    text_color: QColor,
    halo_color: QColor,
    flags: Qt.AlignmentFlag = Qt.AlignmentFlag.AlignCenter,
) -> None:
    """Draw crisp small cartographic text with a subtle 4-direction readability halo."""

    painter.setPen(halo_color)
    for dx, dy in ((-1.0, 0.0), (1.0, 0.0), (0.0, -1.0), (0.0, 1.0)):
        painter.drawText(rect.translated(dx, dy), flags, text)
    painter.setPen(text_color)
    painter.drawText(rect, flags, text)


def _format_hu(value: float) -> str:
    rounded = int(round(value))
    return f"{rounded}"


def draw_topo_sector_grid(
    painter: QPainter,
    map_rect: QRectF,
    *,
    world_min_x: float,
    world_max_y: float,
    world_width_hu: float,
    world_height_hu: float,
    show_labels: bool = True,
    visible_rect: QRectF | None = None,
) -> None:
    """Draw the in-game minimap sector grid (A.. west to east, 1.. south to north) on Main and Minimap."""

    if world_width_hu <= 0.0 or world_height_hu <= 0.0:
        return
    if map_rect.width() < 24.0 or map_rect.height() < 24.0:
        return

    grid = overview_sector_grid(
        world_width_hu,
        world_height_hu,
        center_x_hu=world_min_x + world_width_hu / 2.0,
        center_y_hu=world_max_y - world_height_hu / 2.0,
    )
    px_per_hu_x = map_rect.width() / world_width_hu
    px_per_hu_y = map_rect.height() / world_height_hu

    def column_x(col: int) -> float:
        return map_rect.left() + (grid.left_hu + col * grid.step_hu - world_min_x) * px_per_hu_x

    def row_y(row: int) -> float:
        return map_rect.top() + (world_max_y - grid.top_hu + row * grid.step_hu) * px_per_hu_y

    painter.save()
    clip = map_rect if visible_rect is None else map_rect.intersected(visible_rect)
    if clip.isEmpty():
        painter.restore()
        return
    painter.setClipRect(clip)

    # Subtle dark hairline + ultra-faint light highlight reads cleanly over both light peaks & dark ocean.
    grid_alpha = 46 if show_labels else 34
    grid_pen = QPen(QColor(18, 22, 28, grid_alpha), 1.0)
    painter.setPen(grid_pen)
    painter.setBrush(Qt.BrushStyle.NoBrush)

    for col in range(1, grid.count):
        x_px = column_x(col)
        if clip.left() <= x_px <= clip.right():
            painter.drawLine(QPointF(x_px, clip.top()), QPointF(x_px, clip.bottom()))

    for row in range(1, grid.count):
        y_px = row_y(row)
        if clip.top() <= y_px <= clip.bottom():
            painter.drawLine(QPointF(clip.left(), y_px), QPointF(clip.right(), y_px))

    if show_labels and map_rect.width() >= 260.0 and map_rect.height() >= 180.0:
        font = _scaled_font(painter.font(), 7.6, QFont.Weight.DemiBold)
        painter.setFont(font)
        text_col = QColor(232, 238, 244, 210)
        pill_bg = QColor(16, 20, 26, 152)
        painter.setPen(Qt.PenStyle.NoPen)

        # Column headers (A, B, C...) tucked cleanly along top edge of visible map area
        top_y = clip.top() + 5.0
        for col in range(grid.count):
            x0 = max(map_rect.left(), column_x(col))
            x1 = min(map_rect.right(), column_x(col + 1))
            if x1 - x0 < 28.0:
                continue
            cx = (max(x0, clip.left()) + min(x1, clip.right())) * 0.5
            if cx < clip.left() + 26.0 or cx > clip.right() - 26.0:
                continue
            tag = grid.column_label(col)
            box = QRectF(cx - 9.0, top_y, 18.0, 14.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pill_bg)
            painter.drawRoundedRect(box, 3.0, 3.0)
            painter.setPen(text_col)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, tag)

        # Row headers (1, 2, 3...) tucked cleanly along left edge of visible map area
        left_x = clip.left() + 5.0
        for row in range(grid.count):
            y0 = max(map_rect.top(), row_y(row))
            y1 = min(map_rect.bottom(), row_y(row + 1))
            if y1 - y0 < 28.0:
                continue
            cy = (max(y0, clip.top()) + min(y1, clip.bottom())) * 0.5
            if cy < clip.top() + 26.0 or cy > clip.bottom() - 68.0:
                continue
            tag = grid.row_label(row)
            box = QRectF(left_x, cy - 7.0, 16.0, 14.0)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(pill_bg)
            painter.drawRoundedRect(box, 3.0, 3.0)
            painter.setPen(text_col)
            painter.drawText(box, Qt.AlignmentFlag.AlignCenter, tag)

    painter.restore()


def draw_topo_contour_labels(
    painter: QPainter,
    topo: TopoRenderResult,
    world_to_screen: Callable[[float, float], tuple[float, float]],
    clip_rect: QRectF,
    *,
    avoid_screen_points: Iterable[tuple[float, float]] = (),
    avoid_rects: Iterable[QRectF] = (),
) -> None:
    """Draw crisp haloed major-contour elevation numbers without colliding with map markers."""

    if not topo.contour_labels or clip_rect.width() < 220.0:
        return

    avoid_pts = list(avoid_screen_points)
    blocked_rects = list(avoid_rects)

    painter.save()
    painter.setClipRect(clip_rect)
    font = _scaled_font(painter.font(), 7.8, QFont.Weight.DemiBold)
    painter.setFont(font)
    fm = painter.fontMetrics()
    text_color = QColor(34, 24, 18, 232)
    halo_color = QColor(244, 238, 220, 215)

    placed_rects: list[QRectF] = []
    for label in topo.contour_labels:
        sx, sy = world_to_screen(label.x_hu, label.y_hu)
        if not clip_rect.adjusted(22.0, 22.0, -22.0, -22.0).contains(QPointF(sx, sy)):
            continue
        if any(math.hypot(sx - ax, sy - ay) < 34.0 for ax, ay in avoid_pts):
            continue
        text = _format_hu(label.elevation_hu)
        tw = float(fm.horizontalAdvance(text)) + 6.0
        th = float(fm.height()) + 2.0
        box = QRectF(sx - tw * 0.5, sy - th * 0.5, tw, th)
        if any(box.adjusted(-4.0, -4.0, 4.0, 4.0).intersects(other) for other in placed_rects):
            continue
        if any(box.adjusted(-4.0, -4.0, 4.0, 4.0).intersects(r) for r in blocked_rects):
            continue
        _draw_halo_text(painter, box, text, text_color, halo_color)
        placed_rects.append(box)

    painter.restore()


def draw_topo_peaks(
    painter: QPainter,
    topo: TopoRenderResult,
    world_to_screen: Callable[[float, float], tuple[float, float]],
    clip_rect: QRectF,
    *,
    compact: bool = False,
    avoid_screen_points: Iterable[tuple[float, float]] = (),
    avoid_rects: Iterable[QRectF] = (),
) -> list[tuple[float, float]]:
    """Draw cartographic summit triangles (and HU spot heights on the main view)."""

    if not topo.peaks:
        return []

    avoid_pts = list(avoid_screen_points)
    blocked_rects = list(avoid_rects)
    drawn_positions: list[tuple[float, float]] = []

    painter.save()
    painter.setClipRect(clip_rect)

    tri_r = 3.0 if compact else 4.6
    min_avoid = 10.0 if compact else 28.0
    if not compact:
        font = _scaled_font(painter.font(), 7.8, QFont.Weight.Bold)
        painter.setFont(font)
        fm = painter.fontMetrics()
    else:
        fm = None

    fill = QColor(246, 232, 178, 225 if compact else 245)
    outline = QPen(QColor(22, 20, 18, 225), 1.0 if compact else 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
    label_fg = QColor(248, 244, 232, 245)
    label_halo = QColor(18, 20, 24, 220)

    placed_boxes: list[QRectF] = []
    for peak in topo.peaks:
        sx, sy = world_to_screen(peak.x_hu, peak.y_hu)
        margin = 6.0 if compact else 18.0
        if not clip_rect.adjusted(margin, margin, -margin, -margin).contains(QPointF(sx, sy)):
            continue
        if any(math.hypot(sx - ax, sy - ay) < min_avoid for ax, ay in avoid_pts):
            continue
        if any(r.contains(QPointF(sx, sy)) for r in blocked_rects):
            continue

        tri = QPolygonF([
            QPointF(sx, sy - tri_r),
            QPointF(sx + tri_r * 0.92, sy + tri_r * 0.72),
            QPointF(sx - tri_r * 0.92, sy + tri_r * 0.72),
        ])
        painter.setPen(outline)
        painter.setBrush(QBrush(fill))
        painter.drawPolygon(tri)
        drawn_positions.append((sx, sy))

        if not compact and fm is not None:
            text = _format_hu(peak.z_hu)
            tw = float(fm.horizontalAdvance(text)) + 4.0
            th = float(fm.height())
            box = QRectF(sx + tri_r + 3.0, sy - th * 0.5, tw, th)
            if box.right() > clip_rect.right() - 8.0:
                box = QRectF(sx - tri_r - 3.0 - tw, sy - th * 0.5, tw, th)
            if not any(box.intersects(b) for b in placed_boxes) and not any(box.intersects(r) for r in blocked_rects):
                _draw_halo_text(painter, box, text, label_fg, label_halo, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
                placed_boxes.append(box)

    painter.restore()
    return drawn_positions


def draw_topo_legend_card(
    painter: QPainter,
    topo: TopoRenderResult,
    visible_rect: QRectF,
) -> QRectF:
    """Draw a studio-grade elevation colorbar & contour card in the top-right of ``visible_rect``.

    Returns the card rectangle so annotations can avoid overlapping it.
    """

    if visible_rect.width() < 280.0 or visible_rect.height() < 150.0:
        return QRectF()

    painter.save()
    title_font = _scaled_font(painter.font(), 7.6, QFont.Weight.DemiBold)
    sub_font = _scaled_font(painter.font(), 7.5, QFont.Weight.Normal)
    tick_font = _scaled_font(painter.font(), 7.4, QFont.Weight.Medium)

    header_left = "ELEVATION (HU)"
    header_right = f"Contours {topo.minor_interval_hu:.0f} / {topo.major_interval_hu:.0f}"

    painter.setFont(title_font)
    fm_title = painter.fontMetrics()
    painter.setFont(sub_font)
    fm_sub = painter.fontMetrics()

    min_content_w = fm_title.horizontalAdvance(header_left) + fm_sub.horizontalAdvance(header_right) + 22.0
    card_w = max(232.0, min(296.0, min_content_w + 22.0))
    card_h = 68.0
    margin = 10.0

    x = visible_rect.right() - card_w - margin
    y = visible_rect.top() + 24.0
    if x < visible_rect.left() + margin or y + card_h > visible_rect.bottom() - margin:
        painter.restore()
        return QRectF()
    card_rect = QRectF(x, y, card_w, card_h)

    # Dark studio glass card matching Mapire theme
    bg_path = QPainterPath()
    bg_path.addRoundedRect(card_rect, 6.0, 6.0)
    painter.fillPath(bg_path, QColor(17, 20, 25, 228))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(92, 106, 124, 155), 1.0))
    painter.drawPath(bg_path)

    pad_x = 10.0
    inner_left = card_rect.left() + pad_x
    inner_w = card_rect.width() - pad_x * 2.0

    # Row 1: Header
    hdr_rect = QRectF(inner_left, card_rect.top() + 5.0, inner_w, 14.0)
    painter.setFont(title_font)
    painter.setPen(QColor("#b8c2d0"))
    painter.drawText(hdr_rect, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, header_left)
    painter.setFont(sub_font)
    painter.setPen(QColor("#8e98a8"))
    painter.drawText(hdr_rect, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter, header_right)

    # Row 2: Exact hypsometric (+ water bathymetry) gradient bar
    bar_rect = QRectF(inner_left, card_rect.top() + 22.0, inner_w, 10.0)
    grad = QLinearGradient(bar_rect.left(), 0.0, bar_rect.right(), 0.0)
    water_split = 0.28 if topo.has_water else 0.0
    if topo.has_water:
        for i in range(7):
            u = i / 6.0
            # Left = deepest water, split = shoreline (depth 0)
            depth = topo.max_water_depth_hu * (1.0 - u)
            r, g, b = topo_water_color_rgb(depth, topo.max_water_depth_hu)
            grad.setColorAt(min(water_split - 0.004, u * water_split), QColor(r, g, b))
    land_samples = 16
    for i in range(land_samples + 1):
        u = i / float(land_samples)
        elev = topo.land_min_hu + u * (topo.land_max_hu - topo.land_min_hu)
        r, g, b = topo_land_color_rgb(elev, topo.land_min_hu, topo.land_max_hu, gamma=topo.land_gamma)
        pos = water_split + u * (1.0 - water_split)
        grad.setColorAt(max(0.0, min(1.0, pos)), QColor(r, g, b))

    bar_path = QPainterPath()
    bar_path.addRoundedRect(bar_rect, 2.5, 2.5)
    painter.fillPath(bar_path, QBrush(grad))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(210, 222, 235, 115), 0.9))
    painter.drawPath(bar_path)

    if topo.has_water:
        wx = bar_rect.left() + bar_rect.width() * water_split
        painter.setPen(QPen(QColor(200, 240, 250, 235), 1.4))
        painter.drawLine(QPointF(wx, bar_rect.top() - 1.5), QPointF(wx, bar_rect.bottom() + 1.5))

    # Row 3: Elevation ticks aligned cleanly under the bar
    painter.setFont(tick_font)
    painter.setPen(QColor("#cfd7e2"))
    tick_y = bar_rect.bottom() + 2.0
    tick_h = 13.0
    if topo.has_water and topo.water_level_hu is not None:
        mid_land = 0.5 * (topo.land_min_hu + topo.land_max_hu)
        ticks = (
            (0.0, _format_hu(topo.min_hu), Qt.AlignmentFlag.AlignLeft),
            (water_split, f"W {_format_hu(topo.water_level_hu)}", Qt.AlignmentFlag.AlignHCenter),
            (water_split + (1.0 - water_split) * 0.5, _format_hu(mid_land), Qt.AlignmentFlag.AlignHCenter),
            (1.0, _format_hu(topo.land_max_hu), Qt.AlignmentFlag.AlignRight),
        )
    else:
        mid_land = 0.5 * (topo.land_min_hu + topo.land_max_hu)
        ticks = (
            (0.0, _format_hu(topo.land_min_hu), Qt.AlignmentFlag.AlignLeft),
            (0.5, _format_hu(mid_land), Qt.AlignmentFlag.AlignHCenter),
            (1.0, _format_hu(topo.land_max_hu), Qt.AlignmentFlag.AlignRight),
        )

    fm_tick = painter.fontMetrics()
    for pos, text, align in ticks:
        tx = bar_rect.left() + bar_rect.width() * pos
        tw = float(fm_tick.horizontalAdvance(text)) + 4.0
        if align == Qt.AlignmentFlag.AlignLeft:
            trect = QRectF(bar_rect.left(), tick_y, tw, tick_h)
        elif align == Qt.AlignmentFlag.AlignRight:
            trect = QRectF(bar_rect.right() - tw, tick_y, tw, tick_h)
        else:
            trect = QRectF(tx - tw * 0.5, tick_y, tw, tick_h)
        painter.drawText(trect, align | Qt.AlignmentFlag.AlignVCenter, text)

    # Row 4: Compact tactical key (Cliff slope, Peak triangle, Water bathymetry step)
    foot_y = card_rect.bottom() - 15.0
    painter.setFont(sub_font)
    cur_x = inner_left

    # Cliff swatch
    swatch = QRectF(cur_x, foot_y + 2.5, 8.0, 8.0)
    painter.setPen(QPen(QColor(180, 186, 196, 140), 0.8))
    painter.setBrush(QBrush(QColor(*TOPO_CLIFF_SWATCH_RGB)))
    painter.drawRoundedRect(swatch, 1.5, 1.5)
    cur_x += 12.0
    cliff_txt = ">34° Cliff"
    cw = float(fm_sub.horizontalAdvance(cliff_txt))
    painter.setPen(QColor("#9aa4b4"))
    painter.drawText(QRectF(cur_x, foot_y, cw + 2.0, 13.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, cliff_txt)
    cur_x += cw + 12.0

    # Peak icon
    tri = QPolygonF([
        QPointF(cur_x + 4.0, foot_y + 2.0),
        QPointF(cur_x + 8.0, foot_y + 10.0),
        QPointF(cur_x, foot_y + 10.0),
    ])
    painter.setPen(QPen(QColor(22, 20, 18, 220), 1.0))
    painter.setBrush(QBrush(QColor(246, 232, 178)))
    painter.drawPolygon(tri)
    cur_x += 12.0
    peak_txt = "Peak"
    pw = float(fm_sub.horizontalAdvance(peak_txt))
    painter.setPen(QColor("#9aa4b4"))
    painter.drawText(QRectF(cur_x, foot_y, pw + 2.0, 13.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, peak_txt)
    cur_x += pw + 12.0

    if topo.has_water and topo.bathymetry_interval_hu is not None:
        w_swatch = QRectF(cur_x, foot_y + 2.5, 8.0, 8.0)
        painter.setPen(QPen(QColor(162, 218, 238, 170), 0.8))
        painter.setBrush(QBrush(QColor(52, 118, 156)))
        painter.drawRoundedRect(w_swatch, 1.5, 1.5)
        cur_x += 12.0
        w_txt = f"Depth {topo.bathymetry_interval_hu:.0f}"
        painter.setPen(QColor("#9aa4b4"))
        painter.drawText(
            QRectF(cur_x, foot_y, max(10.0, card_rect.right() - pad_x - cur_x), 13.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            w_txt,
        )

    painter.restore()
    return card_rect


def draw_topo_scale_bar(
    painter: QPainter,
    scale_px_per_hu: float,
    anchor_rect: QRectF,
    *,
    bottom_clearance_px: float = 34.0,
) -> QRectF:
    """Draw a zoom-aware alternating cartographic HU scale bar above the bottom-left map badge."""

    if anchor_rect.width() < 200.0 or anchor_rect.height() < 120.0 or scale_px_per_hu <= 0.0:
        return QRectF()

    length_hu, length_px = choose_scale_bar_hu(scale_px_per_hu, min_px=64.0, max_px=136.0)
    length_px = max(48.0, min(anchor_rect.width() * 0.35, length_px))

    painter.save()
    font = _scaled_font(painter.font(), 7.6, QFont.Weight.DemiBold)
    painter.setFont(font)
    fm = painter.fontMetrics()
    label = f"{length_hu:,.0f} HU".replace(",", " ")
    label_w = float(fm.horizontalAdvance(label))

    pad_x = 8.0
    box_w = max(length_px, label_w) + pad_x * 2.0
    box_h = 26.0
    box_x = anchor_rect.left() + 8.0
    box_y = anchor_rect.bottom() - bottom_clearance_px - box_h
    if box_y < anchor_rect.top() + 8.0:
        painter.restore()
        return QRectF()

    box = QRectF(box_x, box_y, box_w, box_h)
    bg_path = QPainterPath()
    bg_path.addRoundedRect(box, 4.0, 4.0)
    painter.fillPath(bg_path, QColor(17, 20, 25, 222))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.setPen(QPen(QColor(92, 106, 124, 150), 1.0))
    painter.drawPath(bg_path)

    # Label row
    painter.setPen(QColor("#dce4ee"))
    painter.drawText(
        QRectF(box.left() + pad_x, box.top() + 2.0, box.width() - pad_x * 2.0, 12.0),
        Qt.AlignmentFlag.AlignCenter,
        label,
    )

    # 4-segment alternating dark/light cartographic bar
    bar_x = box.center().x() - length_px * 0.5
    bar_y = box.bottom() - 8.5
    bar_h = 4.5
    seg_w = length_px / 4.0
    for idx in range(4):
        seg = QRectF(bar_x + idx * seg_w, bar_y, seg_w, bar_h)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor("#e5ecf4") if idx % 2 == 0 else QColor("#303846"))
        painter.drawRect(seg)
    painter.setPen(QPen(QColor("#cfd8e4"), 0.85))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRect(QRectF(bar_x, bar_y, length_px, bar_h))

    painter.restore()
    return box


__all__ = [
    "draw_topo_contour_labels",
    "draw_topo_legend_card",
    "draw_topo_peaks",
    "draw_topo_scale_bar",
    "draw_topo_sector_grid",
]
