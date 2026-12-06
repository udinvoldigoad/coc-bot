"""Fast, offline-only matching of explicitly approved building crops."""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import weakref

import cv2
import numpy as np

from core.contracts import BBox, Corner, Detection, ScreenProfile
from vision import config
from vision.building_approval import building_signature
from vision.matching import nms
from vision.tools.crop_templates import read_image


def hud_rectangles(profile):
    rectangles=[]
    for (a,b,c,d),anchor in config.BUILDING_HUD_MASKS:
        if anchor=='TOP_CENTER':
            left,top,right,_=profile.insets
            middle=(left+profile.screen_size[0]-right)/2
            ref_middle=profile.reference_size[0]/2
            box=(round(middle+(a-ref_middle)*profile.scale),round(top+b*profile.scale),
                 round(middle+(c-ref_middle)*profile.scale),round(top+d*profile.scale))
        elif anchor=='BOTTOM_FULL':
            left,_,right,_=profile.insets
            _,y=profile.to_screen((0,b),Corner.BOTTOM_LEFT)
            _,bottom=profile.to_screen((0,d),Corner.BOTTOM_LEFT)
            box=(left,y,profile.screen_size[0]-right,bottom)
        else:
            box=(*profile.to_screen((a,b),anchor),*profile.to_screen((c,d),anchor))
        rectangles.append(box)
    return rectangles


class BuildingMatcher:
    def __init__(self, directory: Path):
        self.templates = []
        self.records = []  # Provenance only for templates accepted by all runtime checks.
        self._scaled_cache = OrderedDict()
        self._coarse_cache = OrderedDict()
        # Executor threads start lazily on the first parallel match. The cleanup
        # callback owns only the pool, so neither it nor the cache retains self.
        self._pool = ThreadPoolExecutor(max_workers=max(1, config.BUILDING_MATCH_WORKERS))
        self._cleanup = weakref.finalize(self, self._pool.shutdown, wait=False)
        path = Path(directory) / config.LABELS_NAME
        catalog = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
        for record in catalog.get('templates', []):
            if record.get('origin') != 'auto_buildings' or record.get('approved') is not True:
                continue
            if record.get('approved_signature') != building_signature(record):
                continue
            if record.get('label') not in config.BUILDING_CROP_SIZE:
                continue
            path = (Path(directory)/record['path']).resolve()
            if not path.is_relative_to(Path(directory).resolve()):
                raise ValueError('Building template path outside template directory.')
            if not path.exists() or hashlib.sha256(path.read_bytes()).hexdigest() != record.get('sha256'):
                continue
            gray = cv2.cvtColor(read_image(path),cv2.COLOR_BGR2GRAY)
            if gray.std() < 1:
                continue
            label=record['label']
            if label=='TownHall' and record.get('level_origin')=='user' and record.get('level') in (9,10,11):
                label=f'TownHall{record["level"]}'
            self.templates.append((label,gray,float(record.get('threshold',config.BUILDING_MATCH_THRESHOLD))))
            self.records.append(record)

    def _scaled(self, scales: tuple[float,...]):
        if scales in self._scaled_cache:
            self._scaled_cache.move_to_end(scales)
            return self._scaled_cache[scales]
        result=[]
        for label,gray,threshold in self.templates:
            sizes=set()
            for scale in scales:
                size=tuple(max(1,round(d*scale*config.BUILDING_MATCH_DOWNSAMPLE)) for d in gray.shape[1::-1])
                if size in sizes:
                    continue
                sizes.add(size)
                patch=cv2.resize(gray,size,interpolation=cv2.INTER_AREA)
                result.append((label,patch,threshold))
        self._scaled_cache[scales] = result
        if len(self._scaled_cache) > config.BUILDING_SCALE_CACHE_SIZE:
            self._scaled_cache.popitem(last=False)
        return result

    def _scaled_with_coarse(self, scales: tuple[float,...]):
        fine = self._scaled(scales)
        key = (scales, id(fine), len(fine))
        if key in self._coarse_cache:
            self._coarse_cache.move_to_end(key)
            return self._coarse_cache[key]
        cf = config.BUILDING_COARSE_FACTOR
        min_c = config.BUILDING_COARSE_MIN_TEMPLATE
        result = []
        for label, patch, threshold in fine:
            csize = (max(1, round(patch.shape[1] * cf)), max(1, round(patch.shape[0] * cf)))
            cpatch = cv2.resize(patch, csize, interpolation=cv2.INTER_AREA) if min(csize) >= min_c else None
            result.append((label, patch, cpatch, threshold))
        self._coarse_cache[key] = result
        if len(self._coarse_cache) > config.BUILDING_SCALE_CACHE_SIZE:
            self._coarse_cache.popitem(last=False)
        return result

    def find(self, image: np.ndarray, profile: ScreenProfile, center):
        if not self.templates or center is None:
            return None, []
        sample=config.BUILDING_MATCH_DOWNSAMPLE
        cx,cy=center
        rx,ry=(round(d*profile.scale) for d in config.BUILDING_SEARCH_RADIUS)
        left,top,right,bottom=profile.insets
        _,army_top=profile.to_screen((0,config.ARMY_TOP),Corner.BOTTOM_LEFT)
        x,y=max(left,cx-rx),max(top,cy-ry)
        r,b=min(image.shape[1]-right,cx+rx),min(image.shape[0]-bottom,army_top,cy+ry)
        if r<=x or b<=y:
            return None,[]
        gray=cv2.cvtColor(image[y:b,x:r],cv2.COLOR_BGR2GRAY)
        gray=cv2.resize(gray,None,fx=sample,fy=sample,interpolation=cv2.INTER_AREA)
        coarse=cv2.resize(gray,None,fx=config.BUILDING_COARSE_FACTOR,
                          fy=config.BUILDING_COARSE_FACTOR,interpolation=cv2.INTER_AREA)
        masks=hud_rectangles(profile)
        gh,gw=gray.shape
        ch_g,cw_g=coarse.shape
        gate_offset=config.BUILDING_COARSE_GATE_OFFSET
        def match_bucket(bucket):
            out=[]
            for p_idx,(label,patch,cpatch,threshold) in bucket:
                found=[]
                h,w=patch.shape
                if h>gh or w>gw:
                    out.append((p_idx,found))
                    continue
                if cpatch is not None and cpatch.shape[0]<=ch_g and cpatch.shape[1]<=cw_g:
                    if cv2.minMaxLoc(cv2.matchTemplate(coarse,cpatch,cv2.TM_CCOEFF_NORMED))[1]<threshold-gate_offset:
                        out.append((p_idx,found))
                        continue
                scores=cv2.matchTemplate(gray,patch,cv2.TM_CCOEFF_NORMED)
                if cv2.minMaxLoc(scores)[1]<threshold:
                    out.append((p_idx,found))
                    continue
                peaks=(scores>=threshold)&(scores==cv2.dilate(scores,None))
                ys,xs=np.where(peaks)
                for idx in np.argsort(scores[ys,xs])[::-1][:config.MAX_MATCHES_PER_TEMPLATE]:
                    px,py=int(xs[idx]),int(ys[idx])
                    box=BBox(x+round(px/sample),y+round(py/sample),round(w/sample),round(h/sample))
                    # Require the whole crop to avoid HUD and the deployment diamond
                    # estimated from the boundary center. Unknown boundary fails closed.
                    bx,by=box.center
                    if abs(bx-cx)/rx+abs(by-cy)/ry>config.BUILDING_DIAMOND_MARGIN:
                        continue
                    if any(box.x<c and box.x+box.w>a and box.y<d and box.y+box.h>b0 for a,b0,c,d in masks):
                        continue
                    found.append(Detection(label,box,float(np.clip(scores[py,px],0,1))))
                out.append((p_idx,found))
            return out
        patches=list(enumerate(self._scaled_with_coarse(tuple(profile.template_scales()))))
        workers=min(max(1,config.BUILDING_MATCH_WORKERS),len(patches))
        if workers<=1:
            ordered=match_bucket(patches)
        else:
            # Native OpenCV releases the GIL; strided buckets spread TownHall patches
            # across workers while sorting by p_idx preserves exact serial NMS tie order.
            buckets=[patches[i::workers] for i in range(workers)]
            ordered=[pair for group in self._pool.map(match_bucket,buckets) for pair in group]
            ordered.sort(key=lambda pair:pair[0])
        found=[d for _,group in ordered for d in group]
        min_dist2=(config.BUILDING_MIN_CENTER_DISTANCE*profile.scale)**2
        kept=[]
        for d in nms(found):
            dx,dy=d.bbox.center
            is_th=d.label.startswith('TownHall')
            if any((p.label.startswith('TownHall') if is_th else p.label==d.label)
                   and (dx-p.bbox.center[0])**2+(dy-p.bbox.center[1])**2<min_dist2 for p in kept):
                continue
            kept.append(d)
        town_hall=next((d for d in kept if d.label.startswith('TownHall')),None)
        return town_hall,[d for d in kept if d.label=='AirDefense']
