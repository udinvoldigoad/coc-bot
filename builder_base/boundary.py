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


def analyze_bb_boundary(
    image: np.ndarray, profile: ScreenProfile,
) -> tuple[bool, bool, list[SpawnPoint], Point | None]:
    """Check both cave flanks, then sample strictly within the outer cliff diamond.

    Fail closed when the cave cannot be verified: guessed spawns on a zoomed map
    could fall inside buildings. All reference points use the profile center anchor.
    """
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    cx, cy = config.BB_CAVE_CENTER
    rx, ry = config.BB_CAVE_CLIFF_RADII
    flanks = []
    half_w, half_h = config.BB_CAVE_FLANK_HALF_SIZE
    for x in (cx - rx, cx + rx):
        x0, y0 = bottom_center(profile, x - half_w, cy - half_h)
        x1, y1 = bottom_center(profile, x + half_w, cy + half_h)
        if x0 < 0 or y0 < 0 or x1 > image.shape[1] or y1 > image.shape[0]:
            return False, True, [], None
        patch = hsv[y0:y1, x0:x1]
        # Water/cliff is saturated blue; buildable paving exposed by zoom is gray-blue.
        lo, hi = config.BB_CAVE_FLANK_HUE
        water = ((patch[:, :, 0] >= lo) & (patch[:, :, 0] <= hi)
                 & (patch[:, :, 1] >= config.BB_CAVE_FLANK_SATURATION))
        flanks.append(float(water.mean()))
    if min(flanks) < config.BB_CAVE_FLANK_MIN_FRACTION:
        return False, True, [], None

    # Work in screen coordinates for masks/hulls; only profile owns the calibration.
    yy,xx = np.indices(hsv.shape[:2])
    scx,scy = bottom_center(profile,cx,cy)
    diamond = (abs(xx-scx)/(rx*profile.scale) + abs(yy-scy)/(ry*profile.scale))
    _,hud = bottom_center(profile,0,config.BB_CAVE_HUD_TOP)
    _,bar = bottom_center(profile,0,config.BB_CAVE_ARMY_TOP)
    inside = (diamond < config.BB_CAVE_INNER_MARGIN) & (yy > hud) & (yy < bar)
    # The cave's dark red line is translucent magenta over blue paving. Bright
    # fire/roof red is not a boundary; require long isometric line support.
    hue,saturation,value = config.BB_CAVE_RED_HSV_MIN
    # Include the outer corridor here: a red envelope that reaches it must
    # nudge or suppress spawns, rather than disappear behind the building ROI.
    red_roi = (diamond < 1.0) & (yy > hud) & (yy < bar)
    red = ((hsv[:,:,0] > hue) & (hsv[:,:,1] > saturation) & (hsv[:,:,2] > value) & red_roi)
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
        # Warm/high-detail buildings distinguish the enemy core from blue cave paving.
        gray = cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        detail = abs(cv2.Laplacian(gray,cv2.CV_32F)) > config.BB_CAVE_STRUCTURE_MIN_DETAIL
        hue, sat, value = config.BB_CAVE_STRUCTURE_HSV
        structures = (inside & (diamond < config.BB_CAVE_STRUCTURE_MARGIN) & (hsv[:,:,0] < hue)
                      & (hsv[:,:,1] > sat) & (hsv[:,:,2] > value) & detail)
        sy,sx = np.where(structures)
        center = (round(float(np.median(sx))),round(float(np.median(sy)))) if len(sx) else (scx,scy)

    return True, True, outer_grass_spawns(profile,hull), center


def outer_grass_spawns(profile: ScreenProfile, red_hull: np.ndarray | None = None) -> list[SpawnPoint]:
    """Sample the cave corridor, optionally excluding an observed red envelope."""
    cx,cy = config.BB_CAVE_CENTER
    rx,_ = config.BB_CAVE_CLIFF_RADII
    outer_x,outer_y = config.BB_CAVE_OUTER_RADII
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
