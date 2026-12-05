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


def _patch(
    hsv: np.ndarray, profile: ScreenProfile, rect_ref: tuple[int, int, int, int],
) -> np.ndarray | None:
    x0, y0 = bottom_center(profile, rect_ref[0], rect_ref[1])
    x1, y1 = bottom_center(profile, rect_ref[2], rect_ref[3])
    if x0 < 0 or y0 < 0 or x1 > hsv.shape[1] or y1 > hsv.shape[0] or x1 <= x0 or y1 <= y0:
        return None
    return hsv[y0:y1, x0:x1]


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


def _detect_bb_geometry(
    hsv: np.ndarray, profile: ScreenProfile,
) -> tuple[tuple[int, int], tuple[int, int], tuple[int, int]] | None:
    """Detect zoomed-out BB map scenery & zoom scale (Forest or Cave, default or max zoom)."""
    cx, cy = config.BB_CAVE_CENTER
    rx, _ = config.BB_CAVE_CLIFF_RADII
    half_w, half_h = config.BB_CAVE_FLANK_HALF_SIZE

    cave_flanks = [
        _cave_flank_score(_patch(hsv, profile, (x - half_w, cy - half_h, x + half_w, cy + half_h)))
        for x in (cx - rx, cx + rx)
    ]
    if min(cave_flanks) >= config.BB_CAVE_FLANK_MIN_FRACTION:
        inner_cave = [
            _cave_flank_score(_patch(hsv, profile, rect))
            for rect in config.BB_CAVE_INNER_FLANK_RECTS
        ]
        if min(inner_cave) >= config.BB_CAVE_INNER_FLANK_MIN_FRACTION:
            return (
                config.BB_MAX_ZOOM_CENTER,
                config.BB_MAX_ZOOM_CLIFF_RADII,
                config.BB_MAX_ZOOM_OUTER_RADII,
            )
        return config.BB_CAVE_CENTER, config.BB_CAVE_CLIFF_RADII, config.BB_CAVE_OUTER_RADII

    forest_far = [
        _is_forest_flank(_patch(hsv, profile, rect))
        for rect in config.BB_FOREST_FAR_FLANK_RECTS
    ]
    if all(forest_far):
        forest_mid = [
            _is_forest_flank(_patch(hsv, profile, rect))
            for rect in config.BB_FOREST_MID_FLANK_RECTS
        ]
        if all(forest_mid):
            return (
                config.BB_MAX_ZOOM_CENTER,
                config.BB_MAX_ZOOM_CLIFF_RADII,
                config.BB_MAX_ZOOM_OUTER_RADII,
            )
        return config.BB_CAVE_CENTER, config.BB_CAVE_CLIFF_RADII, config.BB_CAVE_OUTER_RADII

    return None


def analyze_bb_boundary(
    image: np.ndarray, profile: ScreenProfile,
) -> tuple[bool, bool, list[SpawnPoint], Point | None]:
    """Verify zoomed-out BB flanks (Forest or Cave), then sample strictly on outer grass.

    Fail closed when neither zoomed-out flank signature can be verified: guessed
    spawns on a zoomed map could fall inside buildings. All reference points use
    the profile center anchor.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    geom = _detect_bb_geometry(hsv, profile)
    if geom is None:
        return False, True, [], None
    (cx, cy), (rx, ry), (outer_x, outer_y) = geom

    # Work in screen coordinates for masks/hulls; only profile owns the calibration.
    yy,xx = np.indices(hsv.shape[:2])
    scx,scy = bottom_center(profile,cx,cy)
    diamond = (abs(xx-scx)/(rx*profile.scale) + abs(yy-scy)/(ry*profile.scale))
    _,hud = bottom_center(profile,0,config.BB_CAVE_HUD_TOP)
    _,bar = bottom_center(profile,0,config.BB_CAVE_ARMY_TOP)
    inside = (diamond < config.BB_CAVE_INNER_MARGIN) & (yy > hud) & (yy < bar)
    # Match BOTH cave magenta-red lines AND forest warm-red deploy borders;
    # require long isometric line support so fire/roof pixels are ignored.
    hue,saturation,value = config.BB_CAVE_RED_HSV_MIN
    red_roi = (diamond < 1.0) & (yy > hud) & (yy < bar)
    cave_red = (hsv[:,:,0] > hue) & (hsv[:,:,1] > saturation) & (hsv[:,:,2] > value)
    forest_red = (
        ((hsv[:,:,0] <= config.BB_FOREST_RED_LOW_HUE_MAX)
         | (hsv[:,:,0] >= config.BB_FOREST_RED_HIGH_HUE_MIN))
        & (hsv[:,:,1] >= config.BB_FOREST_RED_MIN_SAT)
        & (hsv[:,:,2] >= config.BB_FOREST_RED_MIN_VAL)
    )
    red = (cave_red | forest_red) & red_roi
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
    if len(red_x) >= config.BB_CAVE_RED_MIN_PIXELS*profile.scale**2:
        hull = cv2.convexHull(np.column_stack((red_x,red_y)).astype(np.int32))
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

    return True, True, outer_grass_spawns(
        profile, hull, center_ref=(cx, cy), cliff_radii=(rx, ry), outer_radii=(outer_x, outer_y)
    ), center


def outer_grass_spawns(
    profile: ScreenProfile,
    red_hull: np.ndarray | None = None,
    *,
    center_ref: tuple[int, int] = config.BB_CAVE_CENTER,
    cliff_radii: tuple[int, int] = config.BB_CAVE_CLIFF_RADII,
    outer_radii: tuple[int, int] = config.BB_CAVE_OUTER_RADII,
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
            for radius in (outer_x, rx-config.BB_CAVE_RED_PADDING):
                x,y = cx+dx*radius, cy+dy*outer_y*radius/outer_x
                lx,ly = config.BB_CAVE_BOTTOM_LEFT_EXCLUSION
                rx_limit,ry_limit = config.BB_CAVE_BOTTOM_RIGHT_EXCLUSION
                if (y < config.BB_CAVE_HUD_TOP or y > config.BB_CAVE_ARMY_TOP
                    or (x < lx and y > ly) or (x > rx_limit and y > ry_limit)):
                    break
                pos = bottom_center(profile,round(x),round(y))
                left,top,right,bottom = profile.insets
                if not (left <= pos[0] < profile.screen_size[0]-right
                        and top <= pos[1] < profile.screen_size[1]-bottom):
                    break
                clearance = config.BB_CAVE_RED_SPAWN_CLEARANCE * profile.scale
                if red_hull is not None and cv2.pointPolygonTest(red_hull,pos,True) >= -clearance:
                    continue
                points.append(SpawnPoint(len(points),pos,side))
                break
    return points
