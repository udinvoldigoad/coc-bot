"""Builder Base 2.0 cave geometry and safe outer-corridor deployment.

The cave is smaller and higher than the Home Village map. Red lines may disappear
between stages, so they refine an observed cave rather than define its extent.
"""
from __future__ import annotations

import cv2
import numpy as np

from core.contracts import Point, ScreenProfile, Side, SpawnPoint
from vision.tools.auto_army import bottom_center
from . import config


def is_bb_cave(image: np.ndarray) -> bool:
    """Recognize cave paving even if a center zoom crop has removed the army UI."""
    h, w = image.shape[:2]
    left, top, right, bottom = config.BB_CAVE_SCENE_RECT
    patch = image[round(top * h):round(bottom * h), round(left * w):round(right * w)]
    if not patch.size:
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    lo, hi = config.BB_CAVE_SCENE_HUE
    cave = ((hsv[:, :, 0] > lo) & (hsv[:, :, 0] < hi)
            & (hsv[:, :, 2] < config.BB_CAVE_SCENE_MAX_VALUE))
    return bool(cave.mean() >= config.BB_CAVE_SCENE_MIN_FRACTION)


def _cave_flank_score(patch: np.ndarray | None) -> float:
    if patch is None or not patch.size:
        return 0.0
    lo, hi = config.BB_CAVE_FLANK_HUE
    water = (
        (patch[:, :, 0] >= lo)
        & (patch[:, :, 0] <= hi)
        & (patch[:, :, 1] >= config.BB_CAVE_FLANK_SATURATION)
    )
    return float(water.mean())


def _is_forest_flank(patch: np.ndarray | None) -> bool:
    if patch is None or not patch.size:
        return False
    h_lo, h_hi = config.BB_FOREST_TREE_HUE
    s_lo, s_hi = config.BB_FOREST_TREE_SAT
    tree = (
        (patch[:, :, 0] >= h_lo)
        & (patch[:, :, 0] <= h_hi)
        & (patch[:, :, 1] >= s_lo)
        & (patch[:, :, 1] <= s_hi)
        & (patch[:, :, 2] <= config.BB_FOREST_TREE_MAX_VALUE)
    )
    v = patch[:, :, 2].astype(np.float32)
    return (
        float(tree.mean()) >= config.BB_FOREST_MIN_FRACTION
        and float(np.median(v)) <= config.BB_FOREST_MAX_MEDIAN_VALUE
        and float(v.std()) >= config.BB_FOREST_MIN_VALUE_STD
    )


def _edge_patch(
    hsv: np.ndarray, profile: ScreenProfile, rect_ref: tuple[int, int, int, int],
) -> np.ndarray | None:
    """Clamped flank patch supporting both 20:9 and narrower 16:9 viewports."""
    h, w = hsv.shape[:2]
    left_in, top_in, right_in, bottom_in = profile.insets
    x0, y0 = bottom_center(profile, rect_ref[0], rect_ref[1])
    x1, y1 = bottom_center(profile, rect_ref[2], rect_ref[3])
    width = max(1, x1 - x0)
    if x0 < left_in:
        x0 = left_in
        x1 = min(w - right_in, x0 + width)
    if x1 > w - right_in:
        x1 = w - right_in
        x0 = max(left_in, x1 - width)
    y0 = max(top_in, y0)
    y1 = min(h - bottom_in, y1)
    if x1 <= x0 or y1 <= y0:
        return None
    return hsv[y0:y1, x0:x1]


def _terrain_masks(hsv: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, s, v = cv2.split(hsv)
    blue = ((h >= config.BB_FLOOR_BLUE_HUE[0]) & (h <= config.BB_FLOOR_BLUE_HUE[1])
            & (s >= config.BB_FLOOR_BLUE_MIN_SAT))
    tree = ((h >= config.BB_FOREST_TREE_HUE[0]) & (h <= config.BB_FOREST_TREE_HUE[1])
            & (s >= config.BB_FOREST_TREE_SAT[0]) & (s <= config.BB_FOREST_TREE_SAT[1])
            & (v <= config.BB_FOREST_TREE_MAX_VALUE))
    return blue, tree


def _floor_geometry(hsv: np.ndarray, profile: ScreenProfile):
    """Fit both camera axes from observed floor edges, never from the red base.

    Each scan row supplies two independent floor edges in isometric u/v
    coordinates (x + y / .722, x - y / .722). A robust diamond fit
    rejects trees, buildings and HUD gaps; cy is searched rather than assumed.
    The connected floor mask is kept separately so red lines are not clipped by
    the fitted diamond (particularly on a panned, crowded bottom-right side).
    """
    blue, tree = _terrain_masks(hsv)
    cave = min(_cave_flank_score(_edge_patch(hsv, profile, r))
               for r in config.BB_FOREST_FAR_FLANK_RECTS) >= config.BB_CAVE_FLANK_MIN_FRACTION
    forest = all(_is_forest_flank(_edge_patch(hsv, profile, r))
                 for r in config.BB_FOREST_FAR_FLANK_RECTS)
    if not cave and not forest:
        return None
    scale = profile.scale
    win = tuple(max(3, round(d * scale)) for d in config.BB_FLOOR_SMOOTH_SIZE)
    if cave:
        floor = ~blue
        smooth = cv2.blur(blue.astype(np.float32), win)
    else:
        h, s, v = cv2.split(hsv)
        floor = ((h >= config.BB_FLOOR_HUE[0]) & (h <= config.BB_FLOOR_HUE[1])
                 & (s <= config.BB_FOREST_GRASS_MAX_SAT) & (v >= config.BB_FOREST_GRASS_MIN_VALUE))
        smooth = cv2.blur(floor.astype(np.float32), win)
    observations = []
    scan_left, scan_center, scan_right = config.BB_FLOOR_SCAN_X
    for y_ref in range(*config.BB_FLOOR_SCAN_Y):
        _, y = bottom_center(profile, scan_center, y_ref)
        if not 0 <= y < hsv.shape[0]:
            continue
        a, _ = bottom_center(profile, scan_left, y_ref)
        mid, _ = bottom_center(profile, scan_center, y_ref)
        z, _ = bottom_center(profile, scan_right, y_ref)
        a, z = max(0, a), min(hsv.shape[1], z)
        row = smooth[y]
        if cave:
            lb = np.where(row[a:mid] > config.BB_FLOOR_CLIFF_FRACTION)[0]
            rb = np.where(row[mid:z] > config.BB_FLOOR_CLIFF_FRACTION)[0]
            if not lb.size or not rb.size:
                continue
            a += int(lb[0])
            z = mid + int(rb[-1])
            ll = np.where(row[a:mid] < config.BB_FLOOR_CAVE_MAX_BLUE)[0]
            rr = np.where(row[mid:z] < config.BB_FLOOR_CAVE_MAX_BLUE)[0]
        else:
            ll = np.where(row[a:mid] > config.BB_FLOOR_FOREST_MIN_GRASS)[0]
            rr = np.where(row[mid:z] > config.BB_FLOOR_FOREST_MIN_GRASS)[0]
        if ll.size and rr.size:
            anchor, _ = bottom_center(profile, scan_center, y_ref)
            observations.append((y_ref, (a + int(ll[0]) - anchor) / scale + scan_center,
                                  (mid + int(rr[-1]) - anchor) / scale + scan_center))
    if len(observations) < config.BB_FLOOR_MIN_ROWS:
        return None
    rows = np.asarray(observations)
    cx = float(np.median((rows[:, 1] + rows[:, 2]) / 2))
    best = None
    ratio = config.BB_ISOMETRIC_Y_RATIO
    for cy in range(*config.BB_FLOOR_CENTER_Y):
        offsets = abs(rows[:, 0] - cy) / ratio
        radius = float(np.median((rows[:, 2] - rows[:, 1]) / 2 + offsets))
        residual = np.r_[abs(rows[:, 1] - (cx - radius + offsets)),
                         abs(rows[:, 2] - (cx + radius - offsets))]
        error = float(np.percentile(residual, config.BB_FLOOR_FIT_PERCENTILE))
        if best is None or error < best[0]:
            best = error, cy, radius
    error, cy, radius = best
    bounds = config.BB_CAVE_FIT_RX if cave else config.BB_FOREST_FIT_RX
    if not bounds[0] <= radius <= bounds[1] or error > config.BB_FLOOR_MAX_ERROR:
        return None
    # Closing repairs small obstacles; only the largest observed floor blob is
    # retained. No fitted-diamond cutoff is applied to the red search region.
    raw = (~blue if cave else ~tree).astype(np.uint8)
    kernel = max(3, round(config.BB_FLOOR_CLOSE * scale))
    raw = cv2.morphologyEx(raw, cv2.MORPH_CLOSE, np.ones((kernel, kernel), np.uint8))
    _, top = bottom_center(profile, 0, config.BB_FLOOR_VIEW_TOP)
    _, bottom = bottom_center(profile, 0, config.BB_CAVE_ARMY_TOP)
    raw[:max(0, top)] = 0
    raw[max(0, bottom):] = 0
    count, labels, stats, _ = cv2.connectedComponentsWithStats(raw)
    if count <= 1:
        return None
    playable = labels == (1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])))
    rx = round(radius)
    ry = round(radius * ratio)
    outer = rx - config.BB_FOREST_OUTER_INSET
    # Cave obstacle pines are brighter than the dark outer forest canopy.
    vegetation = cv2.inRange(hsv, config.BB_CAVE_VEGETATION_HSV_LOW,
                             config.BB_CAVE_VEGETATION_HSV_HIGH) > 0
    terrain = (blue | vegetation) if cave else tree
    return ((round(cx), cy), (rx, ry), (outer, round(outer * ratio))), playable, terrain, cave


def _detect_bb_geometry(hsv: np.ndarray, profile: ScreenProfile):
    result = _floor_geometry(hsv, profile)
    return result[0] if result else None


def _red_boundary(hsv: np.ndarray, playable: np.ndarray, profile: ScreenProfile, *, cave: bool = True):
    """Return supported deploy-line pixels and their conservative convex envelope."""
    # Match BOTH cave magenta-red lines AND forest warm-red deploy borders;
    # require long isometric line support so fire/roof pixels are ignored.
    hue,saturation,value = config.BB_CAVE_RED_HSV_MIN
    red_roi = playable
    cave_red = (hsv[:,:,0] > hue) & (hsv[:,:,1] > saturation) & (hsv[:,:,2] > value)
    forest_red = (
        ((hsv[:,:,0] <= config.BB_FOREST_RED_LOW_HUE_MAX)
         | (hsv[:,:,0] >= config.BB_FOREST_RED_HIGH_HUE_MIN))
        & (hsv[:,:,1] >= config.BB_FOREST_RED_MIN_SAT)
        & (hsv[:,:,2] >= config.BB_FOREST_RED_MIN_VAL)
    )
    red = ((cave_red | forest_red) if cave else forest_red) & red_roi
    lines = cv2.HoughLinesP(red.astype(np.uint8), 1, np.pi/360,
                           threshold=max(15,round(config.BB_CAVE_RED_LINE_THRESHOLD*profile.scale)),
                           minLineLength=round(config.BB_CAVE_RED_LINE_MIN_LENGTH*profile.scale),
                           maxLineGap=round(config.BB_CAVE_RED_LINE_MAX_GAP*profile.scale))
    support = np.zeros(red.shape,np.uint8)
    if lines is not None:
        for x0,y0,x1,y1 in lines.reshape(-1,4):
            lo,hi = config.BB_CAVE_RED_LINE_SLOPES
            if lo < abs((y1-y0)/(float(x1-x0) or 1e-5)) < hi:
                cv2.line(support,(x0,y0),(x1,y1),1,
                         max(3,round(config.BB_CAVE_RED_SUPPORT_WIDTH*profile.scale)))
    red &= support > 0
    red_y,red_x = np.where(red)
    hull = None
    if len(red_x) >= config.BB_CAVE_RED_MIN_PIXELS * profile.scale**2:
        hull = cv2.convexHull(np.column_stack((red_x, red_y)).astype(np.int32))
    return red, hull


def analyze_bb_boundary(
    image: np.ndarray, profile: ScreenProfile,
) -> tuple[bool, bool, list[SpawnPoint], Point | None]:
    """Verify zoomed-out BB flanks (Forest or Cave), then sample strictly on outer grass.

    Fail closed when neither zoomed-out flank signature can be verified: guessed
    spawns on a zoomed map could fall inside buildings. All reference points use
    the profile center anchor.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    floor_result = _floor_geometry(hsv, profile)
    if floor_result is None:
        return False, True, [], None
    geom, playable, terrain, cave = floor_result
    (cx, cy), (rx, ry), (outer_x, outer_y) = geom

    # Work in screen coordinates for masks/hulls; only profile owns the calibration.
    yy,xx = np.indices(hsv.shape[:2])
    scx,scy = bottom_center(profile,cx,cy)
    diamond = (abs(xx-scx)/(rx*profile.scale) + abs(yy-scy)/(ry*profile.scale))
    _,hud = bottom_center(profile,0,config.BB_CAVE_HUD_TOP)
    _,bar = bottom_center(profile,0,config.BB_CAVE_ARMY_TOP)
    inside = (diamond < config.BB_CAVE_INNER_MARGIN) & (yy > hud) & (yy < bar)
    red, hull = _red_boundary(hsv, playable, profile, cave=cave)
    red_y, red_x = np.where(red)
    if hull is not None:
        center = (round((int(red_x.min())+int(red_x.max()))/2),
                  round((int(red_y.min())+int(red_y.max()))/2))
    else:
        # Warm/high-detail buildings distinguish the enemy core from grass/cave paving.
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        detail = abs(cv2.Laplacian(gray,cv2.CV_32F)) > config.BB_CAVE_STRUCTURE_MIN_DETAIL
        hue, sat, value = config.BB_CAVE_STRUCTURE_HSV
        structures = (inside & (diamond < config.BB_CAVE_STRUCTURE_MARGIN) & (hsv[:,:,0] < hue)
                      & (hsv[:,:,1] > sat) & (hsv[:,:,2] > value) & detail)
        sy,sx = np.where(structures)
        center = (round(float(np.median(sx))),round(float(np.median(sy)))) if len(sx) else (scx,scy)

    radius = max(1, round(config.BB_RED_EXCLUSION_RADIUS * profile.scale))
    exclusion = cv2.dilate(red.astype(np.uint8), cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))) > 0
    points = outer_grass_spawns(
        profile, hull, center_ref=(cx, cy), cliff_radii=(rx, ry), outer_radii=(outer_x, outer_y),
        playable=playable, terrain=terrain, red_exclusion=exclusion, cave=cave,
    )
    if len(points) < config.BB_MIN_SAFE_SPAWNS or len({p.side for p in points}) < config.BB_MIN_SAFE_SIDES:
        return False, True, [], None
    return True, True, points, center


def outer_grass_spawns(
    profile: ScreenProfile,
    red_hull: np.ndarray | None = None,
    *,
    center_ref: tuple[int, int] = config.BB_CAVE_CENTER,
    cliff_radii: tuple[int, int] = config.BB_CAVE_CLIFF_RADII,
    outer_radii: tuple[int, int] = config.BB_CAVE_OUTER_RADII,
    playable: np.ndarray | None = None,
    terrain: np.ndarray | None = None,
    red_exclusion: np.ndarray | None = None,
    cave: bool = True,
) -> list[SpawnPoint]:
    """Sample the outer BB corridor, optionally excluding an observed red envelope."""
    cx,cy = center_ref
    rx,_ = cliff_radii
    outer_x,outer_y = outer_radii
    sides = [
        (Side.TOP_LEFT,(-1,0),(0,-1)),
        (Side.TOP_RIGHT,(0,-1),(1,0)),
        (Side.BOTTOM_LEFT,(-1,0),(0,1)),
        (Side.BOTTOM_RIGHT,(0,1),(1,0)),
    ]
    points = []
    for side,start,end in sides:
        for t in np.linspace(*config.BB_CAVE_SAMPLE_RANGE, config.BB_CAVE_SAMPLES_PER_SIDE):
            dx = start[0]*(1-t)+end[0]*t
            dy = start[1]*(1-t)+end[1]*t
            radii = (outer_x, rx-config.BB_CAVE_RED_PADDING) if playable is None else range(
                rx - config.BB_FLOOR_SPAWN_INSET, round(rx * config.BB_FLOOR_SPAWN_MIN_RADIUS), -config.BB_FLOOR_RADIAL_STEP)
            for radius in radii:
                x,y = cx+dx*radius, cy+dy*outer_y*radius/outer_x
                lx,ly = config.BB_CAVE_BOTTOM_LEFT_EXCLUSION
                rx_limit,ry_limit = config.BB_CAVE_BOTTOM_RIGHT_EXCLUSION
                if (y < config.BB_CAVE_HUD_TOP or y > config.BB_CAVE_ARMY_TOP
                    or (x < lx and y > ly) or (x > rx_limit and y > ry_limit)):
                    continue
                pos = bottom_center(profile,round(x),round(y))
                left,top,right,bottom = profile.insets
                if not (left <= pos[0] < profile.screen_size[0]-right
                        and top <= pos[1] < profile.screen_size[1]-bottom):
                    break
                # Validate the snapped pixel too: rounding at a smaller screen
                # must never move a nominally safe point across a HUD edge.
                ax, ay = bottom_center(profile, 0, 0)
                ref_x, ref_y = (pos[0]-ax)/profile.scale, (pos[1]-ay)/profile.scale
                if (ref_y < config.BB_CAVE_HUD_TOP or ref_y > config.BB_CAVE_ARMY_TOP
                    or (ref_x < lx and ref_y > ly) or (ref_x > rx_limit and ref_y > ry_limit)):
                    continue
                clearance = config.BB_CAVE_RED_SPAWN_CLEARANCE * profile.scale
                if red_hull is not None and cv2.pointPolygonTest(red_hull,pos,True) >= -clearance:
                    continue
                if playable is not None:
                    px, py = pos
                    if not playable[py, px] or terrain[py, px]:
                        continue
                    if red_exclusion is not None and red_exclusion[py, px]:
                        continue
                    half = max(1, round(config.BB_FLOOR_PATCH_SIZE * profile.scale / 2))
                    # Check the tap footprint AND an outward footprint, including
                    # the cliff-facing edge where the old detector placed taps.
                    safe = True
                    for shift in (0, config.BB_FLOOR_PATCH_SIZE):
                        qx = pos[0] + round(np.sign(dx) * shift * profile.scale)
                        qy = pos[1] + round(np.sign(dy) * shift * config.BB_ISOMETRIC_Y_RATIO * profile.scale)
                        patch = terrain[qy-half:qy+half, qx-half:qx+half]
                        if patch.shape != (2*half, 2*half) or patch.mean() > (config.BB_FLOOR_CAVE_PATCH_MAX if cave else config.BB_FLOOR_FOREST_PATCH_MAX):
                            safe = False
                            break
                    if not safe:
                        continue
                points.append(SpawnPoint(len(points),pos,side))
                break
    return points
