"""Detect deployment envelopes without reading localized UI text.

Bottom occlusion and calibrated camera validity are independent of the spawn
mask. At maximum zoom only, a transparent outline can use the outer map strip.
"""

from __future__ import annotations

from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from functools import lru_cache
import math
import threading

import cv2
import numpy as np

from core.contracts import Corner, ScreenProfile, Side, SpawnPoint
from vision import config


@lru_cache(maxsize=128)
def _landmark_template(path, scale: float) -> np.ndarray:
    image = cv2.imread(str(path))
    if image is None:
        raise FileNotFoundError(f"Template zoom tidak terbaca: {path}")
    size = tuple(max(1, round(d * scale)) for d in image.shape[1::-1])
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


_POOL: ThreadPoolExecutor | None = None
_POOL_LOCK = threading.Lock()


def _match_pool() -> ThreadPoolExecutor:
    """One lazily created, bounded pool reused for the whole process.

    It is a module global, so it is never collected while matches run and never
    multiplied per call; concurrent.futures joins its idle workers at exit.
    """
    global _POOL
    with _POOL_LOCK:
        if _POOL is None:
            _POOL = ThreadPoolExecutor(max_workers=max(1, config.ZOOM_MATCH_WORKERS),
                                       thread_name_prefix="zoom-landmark")
        return _POOL


def _fits(template: np.ndarray, view: np.ndarray) -> bool:
    return all(a <= b for a, b in zip(template.shape[:2], view.shape[:2]))


def _best(view: np.ndarray, template: np.ndarray) -> float:
    return float(cv2.minMaxLoc(cv2.matchTemplate(view, template, cv2.TM_CCOEFF_NORMED))[1])


def _match_landmark(fine: np.ndarray, coarse: np.ndarray, path, threshold: float,
                    scale: float, exhaustive: bool = False):
    """Return (coarse_max, fine_max) for one landmark scale.

    fine_max is the exact full-resolution TM_CCOEFF_NORMED maximum over the
    re-scored region; None means the coarse pass ruled this scale out.
    coarse_max is None when the template was matched at full resolution only.
    """
    template = _landmark_template(path, scale)
    if not _fits(template, fine):
        return None, None
    factor = config.ZOOM_COARSE_FACTOR
    small = _landmark_template(path, scale * factor)
    if min(small.shape[:2]) < config.ZOOM_COARSE_MIN_TEMPLATE or not _fits(small, coarse):
        return None, _best(fine, template)
    scores = cv2.matchTemplate(coarse, small, cv2.TM_CCOEFF_NORMED)
    coarse_max = float(cv2.minMaxLoc(scores)[1])
    if exhaustive:
        return coarse_max, _best(fine, template)
    peaks = (scores >= threshold - config.ZOOM_COARSE_GATE_OFFSET).astype(np.uint8)
    if not peaks.any():
        return coarse_max, None
    count, _, stats, _ = cv2.connectedComponentsWithStats(peaks, connectivity=8)
    if count - 1 > config.ZOOM_COARSE_MAX_ROIS:
        return coarse_max, _best(fine, template)
    # Coarse top-left (x, y) covers fine top-left x / factor; the fine score at
    # a position depends only on the window under the template, so an ROI
    # crop gives the same scores as the full view at those positions.
    th, tw = template.shape[:2]
    max_x, max_y = fine.shape[1] - tw, fine.shape[0] - th
    pad = config.ZOOM_COARSE_ROI_PAD
    best = -1.0
    for x, y, w, h, _ in stats[1:]:
        x0 = max(0, math.floor((x - pad) / factor))
        y0 = max(0, math.floor((y - pad) / factor))
        x1 = min(max_x, math.ceil((x + w - 1 + pad) / factor))
        y1 = min(max_y, math.ceil((y + h - 1 + pad) / factor))
        if x1 < x0 or y1 < y0:
            continue
        best = max(best, _best(fine[y0:y1 + th, x0:x1 + tw], template))
    return coarse_max, best


def _landmark_jobs(image: np.ndarray, profile: ScreenProfile, army_top: int):
    left, top, right, _ = profile.insets
    view = image[top:army_top, left:image.shape[1] - right]
    sample = config.ZOOM_MATCH_DOWNSAMPLE
    # Both pyramid levels are resized once per frame and shared by all jobs.
    fine = cv2.resize(view, None, fx=sample, fy=sample, interpolation=cv2.INTER_AREA)
    factor = config.ZOOM_COARSE_FACTOR
    coarse = cv2.resize(fine, None, fx=factor, fy=factor, interpolation=cv2.INTER_AREA)
    scales = sorted({ui * camera * sample for ui in profile.template_scales()
                     for camera in config.ZOOM_CAMERA_MAGNIFICATIONS})
    # Largest (most expensive) scales first so the pool tail stays short.
    return fine, coarse, [(path, threshold, scale) for scale in reversed(scales)
                          for path, threshold in config.ZOOM_LANDMARKS]


def landmark_scores(image: np.ndarray, profile: ScreenProfile, army_top: int,
                    exhaustive: bool = False) -> dict:
    """Diagnostics: {(template_name, scale): (coarse_max, fine_max)}."""
    fine, coarse, jobs = _landmark_jobs(image, profile, army_top)
    futures = {(path.stem, scale): _match_pool().submit(_match_landmark, fine, coarse,
                                                         path, threshold, scale, exhaustive)
               for path, threshold, scale in jobs}
    return {key: future.result() for key, future in futures.items()}


def oversized_landmark(image: np.ndarray, profile: ScreenProfile, army_top: int) -> bool:
    """Reject a close camera using text-free world icons, even after a pan.

    These crops only provide negative zoom evidence, not building detections.
    Missing/unrecognized building variants leave the geometric check in charge.
    Device scaling always comes from the supplied ScreenProfile.
    Coarse-to-fine: the decision always uses the full-resolution score; the
    coarse pass only skips scales with no plausible peak. Returns on the first
    firing scale and cancels the jobs that have not started yet.
    """
    fine, coarse, jobs = _landmark_jobs(image, profile, army_top)
    pool = _match_pool()
    pending = {pool.submit(_match_landmark, fine, coarse, path, threshold, scale): threshold
               for path, threshold, scale in jobs}
    try:
        remaining = set(pending)
        while remaining:
            done, remaining = wait(remaining, return_when=FIRST_COMPLETED)
            for future in done:
                _, score = future.result()
                if score is not None and score >= pending[future]:
                    return True
        return False
    finally:
        for future in pending:
            future.cancel()


def zoom_from_upper_edges(fits: dict[Side, tuple[float, float]], profile: ScreenProfile) -> bool:
    """Classify the calibrated viewport without needing hidden lower edges.

    Deployment outlines follow individual buildings, not four straight sides.
    Their fitted upper runs can meet above the screenshot even at maximum zoom.
    Use a bounded, fixture-calibrated extrapolation allowance and lateral
    clearance at the reference mid-height. Internal walls can pass this check;
    analyze_boundary also checks for oversized world icons.
    """
    if Side.TOP_LEFT not in fits or Side.TOP_RIGHT not in fits:
        return False
    lm, lb = fits[Side.TOP_LEFT]
    rm, rb = fits[Side.TOP_RIGHT]
    if not np.isfinite([lm, lb, rm, rb]).all() or lm >= 0 or rm <= 0:
        return False
    top_x = (rb - lb) / (lm - rm)
    top_y = lm * top_x + lb
    rw, rh = profile.reference_size
    _, probe_y = profile.to_screen((rw // 2, rh // 2), Corner.TOP_LEFT)
    left_x, right_x = (probe_y - lb) / lm, (probe_y - rb) / rm
    left, top, right, _ = profile.insets
    clearance = config.ZOOM_SIDE_CLEARANCE * profile.scale
    allowance = config.ZOOM_TOP_EXTRAPOLATION_ALLOWANCE * profile.scale
    return bool(top_y >= top - allowance
                and left + clearance <= left_x < top_x < right_x
                and right_x <= profile.screen_size[0] - right - clearance)


def _calibrated_boundary(image: np.ndarray, profile: ScreenProfile):
    """Retain the original HSV camera/occlusion calibration unchanged."""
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

    margin = config.DEPLOY_EDGE_MARGIN * profile.scale
    zoom_ok = (zoom_from_upper_edges(fits, profile)
               and not oversized_landmark(image, profile, army_top))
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
    return zoom_ok, hidden_bottom, [], center


def _spawn_envelopes(image: np.ndarray, profile: ScreenProfile, zoom_ok: bool = False):
    """Find supported outer runs in isometric coordinates, never internal taps.

    Local red excess survives the scouting alpha pulse even when red over a
    bright surface has a yellow HSV hue. It does not assume a scenery color.
    Camera classification deliberately retains its separately calibrated mask.
    """
    height, width = image.shape[:2]
    left, top, right, bottom = profile.insets
    _, army_top = profile.to_screen((0, config.ARMY_TOP), Corner.BOTTOM_LEFT)
    army_top = min(height - bottom, army_top)
    b, g, r = cv2.split(image.astype(np.float32))
    excess = r - (g + b) * 0.5
    kernel = max(3, round(config.BOUNDARY_RED_BLUR * profile.scale) | 1)
    contrast = excess - cv2.blur(excess, (kernel, kernel))
    dx, dy = (max(1, round(v * profile.scale)) for v in config.BOUNDARY_RED_RIDGE_OFFSET)
    # A thin ridge is redder than BOTH flanks. A forest path or a scenery
    # border can have high local contrast on one flank, but is not a ridge.
    ridges = []
    for offset in (dx, -dx):
        before = np.roll(excess, (dy, offset), axis=(0, 1))
        after = np.roll(excess, (-dy, -offset), axis=(0, 1))
        ridges.append((excess - before > config.BOUNDARY_RED_RIDGE)
                      & (excess - after > config.BOUNDARY_RED_RIDGE))
    local = ((contrast > config.BOUNDARY_RED_CONTRAST)
             & (ridges[0] | ridges[1])
             & (r > b + config.BOUNDARY_RED_BLUE_MARGIN)
             & (r > config.BOUNDARY_RED_MIN_VALUE)).astype(np.uint8) * 255
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    mask = cv2.bitwise_or(local, cv2.inRange(hsv, config.DEPLOY_HSV_LOW, config.DEPLOY_HSV_HIGH))
    mask[:top] = 0
    mask[army_top:] = 0
    mask[:, :left] = 0
    if right:
        mask[:, width - right:] = 0
    ui_rects = []
    for a, b, c, d in config.BOUNDARY_UI_MASKS:
        corner = profile.nearest_corner(((a + c) // 2, (b + d) // 2))
        ax, ay = profile.to_screen((a, b), corner)
        bx, by = profile.to_screen((c, d), corner)
        ui_rects.append((ax, ay, bx, by))
        cv2.rectangle(mask, (ax, ay), (bx, by), 0, -1)
    lines = cv2.HoughLinesP(mask, 1, np.pi / 180,
                           max(1, round(config.BOUNDARY_HOUGH_THRESHOLD * profile.scale)),
                           minLineLength=max(1, round(config.DEPLOY_LINE_MIN_LENGTH * profile.scale)),
                           maxLineGap=max(1, round(config.DEPLOY_LINE_MAX_GAP * profile.scale)))
    # At the calibrated camera the village is centered in the safe viewport.
    # A bounded diamond excludes forest fences without using their colors.
    cx, cy = (left + width - right) / 2, (top + height - bottom) / 2
    m = config.BOUNDARY_ISOMETRIC_SLOPE
    minimum = config.BOUNDARY_OUTWARD_MIN * profile.scale
    maximum = config.BOUNDARY_OUTWARD_MAX * profile.scale
    groups = {side: [] for side in Side}
    points = []
    radius = max(1, round(profile.scale))
    supported = cv2.dilate(mask, np.ones((2 * radius + 1, 2 * radius + 1), np.uint8))
    for x1, y1, x2, y2 in ([] if lines is None else lines.reshape(-1, 4).astype(float)):
        if x1 == x2:
            continue
        slope = (y2 - y1) / (x2 - x1)
        if abs(abs(slope) - m) > config.BOUNDARY_LINE_SLOPE_TOLERANCE:
            continue
        # Hough's gap allowance also links scattered scenery texture. Require
        # a nearly continuous thin run, not just votes somewhere along a line.
        count = max(2, round(math.hypot(x2 - x1, y2 - y1)))
        xs = np.linspace(x1, x2, count).astype(int)
        ys = np.linspace(y1, y2, count).astype(int)
        if np.mean(supported[ys, xs] > 0) < config.BOUNDARY_LINE_COVERAGE:
            continue
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        u, v = my - cy - m * (mx - cx), my - cy + m * (mx - cx)
        outward = abs(u if slope > 0 else v)
        if not minimum <= outward <= maximum:
            continue
        # Also bound the other axis: peripheral forest diagonals are not village.
        if max(abs(y - cy - m * (x - cx)) for x, y in ((x1, y1), (x2, y2))) > maximum:
            continue
        if max(abs(y - cy + m * (x - cx)) for x, y in ((x1, y1), (x2, y2))) > maximum:
            continue
        side = ((Side.TOP_RIGHT if u < 0 else Side.BOTTOM_LEFT) if slope > 0
                else (Side.TOP_LEFT if v < 0 else Side.BOTTOM_RIGHT))
        upper = side in (Side.TOP_LEFT, Side.TOP_RIGHT)
        on_right = side in (Side.TOP_RIGHT, Side.BOTTOM_RIGHT)
        if (upper and my > cy) or (not upper and my < cy):
            continue
        if (on_right and mx < cx) or (not on_right and mx > cx):
            continue
        groups[side].append((outward, x1, y1, x2, y2))
        points.extend(((x1, y1), (x2, y2)))
    hull = cv2.convexHull(np.asarray(points, np.float32)) if points else None
    result = []
    spacing = config.SPAWN_SPACING * profile.scale
    margin = config.DEPLOY_EDGE_MARGIN * profile.scale
    cluster = config.BOUNDARY_OUTER_CLUSTER * profile.scale
    for side, group in groups.items():
        # Search from the outside in; a long internal wall cannot outvote a
        # supported outer boundary. Nearby duplicate Hough runs do not add span.
        chosen = None
        for anchor in sorted(group, reverse=True):
            inliers = [s for s in group if anchor[0] - cluster <= s[0] <= anchor[0]]
            intervals = sorted((min(s[1], s[3]), max(s[1], s[3])) for s in inliers)
            coverage = 0.0
            end = -float('inf')
            for a, b in intervals:
                coverage += max(0, b - max(a, end))
                end = max(end, b)
            if coverage * math.hypot(1, m) >= config.BOUNDARY_OUTER_SUPPORT * profile.scale:
                chosen = inliers
                break
        # Parallel support of the entire valid red hull makes the connecting
        # chord safe as well, not merely its sampled endpoints.
        positive = side in (Side.BOTTOM_LEFT, Side.BOTTOM_RIGHT)
        slope = m if side in (Side.TOP_RIGHT, Side.BOTTOM_LEFT) else -m
        sign = 1 if positive else -1
        if chosen is None:
            if not zoom_ok:
                continue
            # During the near-transparent phase, use the calibrated outer map
            # strip only at the already-verified maximum camera zoom. This is
            # independent of scenery color and never certifies camera zoom.
            outward = config.BOUNDARY_FALLBACK_OUTWARD * profile.scale
            if any(sign * (y - cy - slope * (x - cx)) >= outward - margin for x, y in points):
                continue
            if side in (Side.TOP_LEFT, Side.BOTTOM_LEFT):
                start, stop = cx - outward / m, cx
            else:
                start, stop = cx, cx + outward / m
        else:
            outward = max(s[0] for s in chosen)
            outward = max(outward, max(sign * (y - cy - slope * (x - cx)) for x, y in points))
            outward += config.SPAWN_DISTANCE * profile.scale * math.hypot(1, m)
            # Project staggered credible runs onto the same outer support.
            start = min(min(s[1], s[3]) for s in group)
            stop = max(max(s[1], s[3]) for s in group)
        intercept = cy - slope * cx + sign * outward
        if stop - start < config.BOUNDARY_OUTER_MIN_SPAN * profile.scale:
            continue
        step = spacing / math.hypot(1, m)
        for x in np.arange(start, stop + 0.5, step):
            x, y = round(float(x)), round(float(slope * x + intercept))
            if not (left + margin <= x < width - right - margin and top + margin <= y < army_top - margin):
                continue
            if positive and y < config.BOUNDARY_SIDE_BOTTOM_LIMIT * height:
                continue
            if not positive and y > config.BOUNDARY_SIDE_TOP_LIMIT * height:
                continue
            if any(a <= x <= c and b <= y <= d for a, b, c, d in ui_rects):
                continue
            if hull is not None and cv2.pointPolygonTest(hull, (float(x), float(y)), False) >= 0:
                continue
            if chosen is None:
                # A builder hut or scenery obstacle can intrude into the map
                # strip. Require a quiet local surface for fallback taps; this
                # uses color variation, never a particular ground color.
                radius = max(1, round(config.BOUNDARY_GROUND_PATCH_RADIUS * profile.scale))
                patch = image[max(top, y - radius):min(army_top, y + radius + 1),
                              max(left, x - radius):min(width - right, x + radius + 1)]
                if np.max(cv2.meanStdDev(patch)[1]) > config.BOUNDARY_GROUND_MAX_STD:
                    continue
            if any(math.hypot(x - sp.pos[0], y - sp.pos[1]) < margin for sp in result):
                continue
            result.append(SpawnPoint(len(result), (x, y), side))
    return result


def analyze_boundary(image: np.ndarray, profile: ScreenProfile):
    zoom_ok, hidden_bottom, _, center = _calibrated_boundary(image, profile)
    spawns = _spawn_envelopes(image, profile, zoom_ok)
    # Downsampling can erase the narrow HSV band altogether (026/027 at
    # 1200x540). Only when that original calibration has NO geometry, recover
    # it from supported local-red upper runs, retaining both original camera
    # checks. This never allows a fallback strip to certify its own zoom.
    if profile.scale < 1 and center is None:
        fits = {}
        distance = config.SPAWN_DISTANCE * profile.scale * math.hypot(1, config.BOUNDARY_ISOMETRIC_SLOPE)
        for side in (Side.TOP_LEFT, Side.TOP_RIGHT):
            group = [s.pos for s in spawns if s.side == side]
            if len(group) < 2:
                continue
            slope = config.BOUNDARY_ISOMETRIC_SLOPE * (-1 if side == Side.TOP_LEFT else 1)
            fits[side] = (slope, float(np.median([y - slope * x for x, y in group])) + distance)
        left, top, right, bottom = profile.insets
        _, army_top = profile.to_screen((0, config.ARMY_TOP), Corner.BOTTOM_LEFT)
        if zoom_from_upper_edges(fits, profile) and not oversized_landmark(image, profile, army_top):
            zoom_ok = True
            height, width = image.shape[:2]
            center = (round((left + width - right) / 2), round((top + height - bottom) / 2))
            bar = cv2.cvtColor(image[army_top:height - bottom, left:width - right], cv2.COLOR_BGR2HSV)
            hidden_bottom = bool(bar.size and np.mean(bar[:, :, 1] > config.READY_SATURATION) > .25)
    return zoom_ok, hidden_bottom, spawns, center
