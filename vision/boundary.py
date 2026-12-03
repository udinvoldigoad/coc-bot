"""Detect visible red deployment edges without reading localized UI text.

Boundary estimates are conservative. Missing side evidence never produces a
fabricated spawn point. Bottom occlusion is independent of zoom validity.
"""

from __future__ import annotations

import cv2
import numpy as np

from core.contracts import Corner, ScreenProfile, Side, SpawnPoint
from vision import config


def analyze_boundary(image: np.ndarray, profile: ScreenProfile):
    height, width = image.shape[:2]
    left, top, right, bottom = profile.insets
    _, army_top = profile.to_screen((0, config.ARMY_TOP), Corner.BOTTOM_LEFT)
    army_top = max(top + 1, min(height - bottom, army_top))
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, config.DEPLOY_HSV_LOW, config.DEPLOY_HSV_HIGH)
    mask[:top] = 0
    mask[army_top:] = 0
    mask[:, :left] = 0
    if right:
        mask[:, width - right:] = 0
    for x1, y1, x2, y2 in config.BOUNDARY_UI_MASKS:
        corner = profile.nearest_corner(((x1 + x2) // 2, (y1 + y2) // 2))
        a = profile.to_screen((x1, y1), corner)
        b = profile.to_screen((x2, y2), corner)
        cv2.rectangle(mask, a, b, 0, -1)
    kernel_size = max(1, round(config.BOUNDARY_MORPH_SIZE * profile.scale))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((kernel_size, kernel_size), np.uint8))
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180, config.BOUNDARY_HOUGH_THRESHOLD,
                            minLineLength=max(1, round(config.DEPLOY_LINE_MIN_LENGTH * profile.scale)),
                            maxLineGap=max(1, round(config.DEPLOY_LINE_MAX_GAP * profile.scale)))
    # A colored army bar gives evidence of an occluding overlay even if the
    # visible red boundary cannot be fitted. It says nothing about camera zoom.
    bar = hsv[army_top:height - bottom, left:width - right]
    bar_visible = bool(bar.size and np.mean(bar[:, :, 1] > config.READY_SATURATION) > 0.25)
    if lines is None:
        return False, False, [], None
    segments = []
    for x1, y1, x2, y2 in lines.reshape(-1, 4):
        if x1 == x2:
            continue
        slope = (int(y2) - int(y1)) / (int(x2) - int(x1))
        if config.DEPLOY_SLOPE_RANGE[0] <= abs(slope) <= config.DEPLOY_SLOPE_RANGE[1]:
            segments.append((int(x1), int(y1), int(x2), int(y2), slope))
    if len(segments) < config.MIN_BOUNDARY_LINES:
        return False, False, [], None
    points = np.array([(x1, y1) for x1, y1, _, _, _ in segments] + [(x2, y2) for _, _, x2, y2, _ in segments], np.int32)
    hull = cv2.convexHull(points)
    center_array = np.mean(hull[:, 0], axis=0)
    cx, cy = center_array
    center = (round(float(cx)), round(float(cy)))
    groups: dict[Side, list] = {side: [] for side in Side}
    for segment in segments:
        x1, y1, x2, y2, slope = segment
        mx = (x1 + x2) / 2
        side = (Side.TOP_RIGHT if mx >= cx else Side.BOTTOM_LEFT) if slope > 0 else (Side.TOP_LEFT if mx < cx else Side.BOTTOM_RIGHT)
        groups[side].append(segment)
    fits = {}
    for side, group in groups.items():
        support = sum(np.hypot(x2 - x1, y2 - y1) for x1, y1, x2, y2, _ in group)
        if support < config.BOUNDARY_MIN_SUPPORT * profile.scale:
            continue
        # Anchor on a long contiguous edge, then reject unrelated red roofs.
        # A global median is dominated by short roof/torch segments on some bases.
        anchor = max(group, key=lambda s: np.hypot(s[2] - s[0], s[3] - s[1]))
        slope = anchor[4]
        intercept = anchor[1] - slope * anchor[0]
        inliers = [s for s in group if abs(s[4] - slope) <= config.BOUNDARY_FIT_SLOPE_TOLERANCE
                   and abs((s[1] - slope * s[0]) - intercept) <= config.BOUNDARY_FIT_INTERCEPT_TOLERANCE * profile.scale]
        slope = float(np.median([s[4] for s in inliers]))
        intercepts = [((s[1] - slope * s[0]) + (s[3] - slope * s[2])) / 2 for s in inliers]
        intercept = float(np.median(intercepts))
        fits[side] = (slope, intercept)

    def intersection(first: Side, second: Side):
        if first not in fits or second not in fits:
            return None
        m1, b1 = fits[first]
        m2, b2 = fits[second]
        if abs(m1 - m2) < 0.01:
            return None
        x = (b2 - b1) / (m1 - m2)
        return x, m1 * x + b1

    top_vertex = intersection(Side.TOP_LEFT, Side.TOP_RIGHT)
    left_vertex = intersection(Side.TOP_LEFT, Side.BOTTOM_LEFT)
    right_vertex = intersection(Side.TOP_RIGHT, Side.BOTTOM_RIGHT)
    bottom_vertex = intersection(Side.BOTTOM_LEFT, Side.BOTTOM_RIGHT)
    margin = config.DEPLOY_EDGE_MARGIN * profile.scale
    clip_margin = config.ZOOM_CLIP_MARGIN * profile.scale
    zoom_ok = bool(top_vertex and left_vertex and right_vertex
                   and top_vertex[1] >= top + clip_margin
                   and left_vertex[0] >= left + clip_margin
                   and right_vertex[0] <= width - right - clip_margin)
    # A jagged red boundary is not a perfect diamond. Extrapolating its bottom
    # from two internal roof/edge segments can falsely declare it visible.
    # Only a complete visible contour surrounding the base certifies visibility.
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    visible_closed_boundary = any(
        cv2.contourArea(c) > config.COMPLETE_BOUNDARY_AREA_FRACTION * cv2.contourArea(hull)
        and cv2.pointPolygonTest(c, (float(cx), float(cy)), False) >= 0
        and cv2.boundingRect(c)[1] + cv2.boundingRect(c)[3] < army_top - margin
        for c in contours
    )
    hidden_bottom = bool(bar_visible and not visible_closed_boundary)
    spawn_points: list[SpawnPoint] = []
    spacing = config.SPAWN_SPACING * profile.scale
    distance = config.SPAWN_DISTANCE * profile.scale
    for side, group in groups.items():
        if side not in fits:
            continue
        for x1, y1, x2, y2, _ in group:
            direction = np.array([x2 - x1, y2 - y1], float)
            length = float(np.linalg.norm(direction))
            normal = np.array([-direction[1], direction[0]]) / length
            midpoint = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
            if np.dot(normal, midpoint - center_array) < 0:
                normal *= -1
            for fraction in np.linspace(0.15, 0.85, max(1, int(length / spacing))):
                candidate = np.array([x1, y1]) + fraction * direction + normal * distance
                x, y = (round(float(v)) for v in candidate)
                if not (left + margin <= x < width - right - margin and top + margin <= y < army_top - margin):
                    continue
                if any(np.hypot(x - sp.pos[0], y - sp.pos[1]) < spacing for sp in spawn_points):
                    continue
                if cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0:
                    continue
                # Never suggest a tap under a fixed scouting UI overlay.
                occluded = False
                for a, b, c, d in config.BOUNDARY_UI_MASKS:
                    corner = profile.nearest_corner(((a + c) // 2, (b + d) // 2))
                    ax, ay = profile.to_screen((a, b), corner)
                    bx, by = profile.to_screen((c, d), corner)
                    if ax <= x <= bx and ay <= y <= by:
                        occluded = True
                        break
                if not occluded:
                    spawn_points.append(SpawnPoint(len(spawn_points), (x, y), side))
    return zoom_ok, hidden_bottom, spawn_points, center
