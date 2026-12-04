"""Discover real building crops with numbered grids; never approve model labels."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from core.contracts import ScreenProfile
from vision import config
from vision.tools.auto_army import IconCrop, cluster_icons, fixture_paths, save_png
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import VisionClient, verify_vision, write_json


def crop_record(record):
    image=read_image(config.PACKAGE_DIR.parent/record['source'])
    x,y,w,h=record['roi']
    crop=image[y:y+h,x:x+w]
    profile=ScreenProfile(tuple(record['source_size']))
    target=tuple(round(d/profile.scale) for d in (w,h))
    return cv2.resize(crop,target,interpolation=cv2.INTER_AREA)


def confirm_crops(records,client):
    """Independently reject wrong/partial grid crops before clustering."""
    accepted=[]
    for offset in range(0,len(records),20):
        batch=records[offset:offset+20]
        sheet=np.full((math.ceil(len(batch)/5)*280,5*240,3),24,np.uint8)
        for i,record in enumerate(batch,1):
            crop=crop_record(record)
            crop=cv2.resize(crop,None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)
            x,y=(i-1)%5*240,(i-1)//5*280
            sheet[y+40:y+40+crop.shape[0],x+5:x+5+crop.shape[1]]=crop
            cv2.putText(sheet,f'#{i}',(x+5,y+25),0,.65,(255,255,255),1)
        answer=client.read_json(sheet,
            'Classify these numbered Clash of Clans building crops independently. '
            'AirDefense is upright rockets on a compact platform, TownHall is the main building. '
            'Reject grass, traps, towers, other buildings, and crops that cut away most of the building. '
            'Town Hall levels 9, 10 and 11 are the target range; report the actual visible level '
            '(including another level if clearly outside that range), rather than forcing a target level. '
            'Return ONLY JSON {"crops":[{"id":1,"label":"AirDefense|TownHall|reject","level":null}]}. '
            'Use null for uncertain level; do not guess. Include every numbered crop.')
        entries=answer.get('crops',[])
        ids=[entry.get('id') for entry in entries]
        if sorted(ids)!=list(range(1,len(batch)+1)):
            raise ValueError('Crop confirmation must return each numbered crop exactly once.')
        for entry in entries:
            record=batch[entry['id']-1]
            if entry.get('label')==record['label']:
                level=entry.get('level')
                if record['label']=='TownHall':
                    if level is not None and (type(level) is not int or level not in (9,10,11)):
                        continue
                    accepted.append(dict(record,level=level,level_origin='llm_proposal',approved=False))
                else:
                    accepted.append(dict(record,level=level,approved=False))
    return accepted


def prepare_candidates(results,client,output=config.TEMPLATE_DIR,classes=None,review_path=None):
    records=confirm_crops([r for result in results for r in result['buildings']],client)
    templates=[]
    for label in sorted({r['label'] for r in records}):
        levels=sorted({str(r.get('level')) for r in records if r['label']==label})
        for level in levels:
            crops=[]
            provenance={}
            for record in records:
                if record['label']!=label or str(record.get('level'))!=level:
                    continue
                crop=crop_record(record)
                sharpness=float(cv2.Laplacian(cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var())
                icon=IconCrop(crop,record['source'],tuple(record['source_size']),tuple(record['roi']),sharpness)
                crops.append(icon)
                provenance[(icon.source,icon.roi)]=record
            for group in cluster_icons(crops):
                best=group[0]
                record=provenance[(best.source,best.roi)]
                name=f'building_{label}_L{level}_{len(templates)+1:03d}'
                relative=f'{config.BUILDING_TEMPLATE_SUBDIR}/{name}.png'
                save_png(output/relative,best.image)
                templates.append(dict(record,name=name,path=relative,category='defense' if label=='AirDefense' else 'town_hall',
                                      origin='auto_buildings',examples=len(group),threshold=config.BUILDING_MATCH_THRESHOLD,
                                      members=[dict(source=c.source,roi=list(c.roi)) for c in group],
                                      sha256=hashlib.sha256((output/relative).read_bytes()).hexdigest()))
    if not templates:
        raise ValueError('No confirmed building crops; review grid/model or add fixtures.')
    from vision.tools.review_labels import load_labels,render_building_review,preserve_building_review
    if review_path is not None:
        preserve_building_review(output)
    labels=load_labels(output)
    scope=set(classes or {r['label'] for r in records})
    old=[r for r in labels['templates'] if r.get('origin')!='auto_buildings' or r['label'] not in scope]
    # Preserve independent army/digit approval. New building entries remain false.
    labels['templates']=old+templates
    write_json(output/config.LABELS_NAME,labels)
    previous_truth=output/config.BUILDING_TRUTH_NAME
    previous=json.loads(previous_truth.read_text(encoding='utf-8')) if previous_truth.exists() else {'fixtures':[]}
    fixtures={f['source']:dict(f,buildings=[r for r in f['buildings'] if r['label'] not in scope]) for f in previous['fixtures']}
    for result in results:
        fixture=fixtures.setdefault(result['source'],dict(source=result['source'],buildings=[],complete=False))
        fixture['buildings'].extend(r for r in records if Path(r['source']).name==result['source'])
        fixture['complete']=False
    truth=dict(approved=False,fixtures=list(fixtures.values()))
    write_json(output/config.BUILDING_TRUTH_NAME,truth)
    render_building_review(output,review_path or config.DEBUG_DIR/'buildings_review.png',
                           classes=classes if review_path else None)
    print(f'Review ready: {len(templates)} templates from {len(records)} confirmed candidates. Approval pending.',flush=True)
    return templates


def numbered_grid(image, cell):
    """Number actual screenshot cells, keeping the returned mapping in pixels."""
    marked = image.copy()
    cells = {}
    for y in range(0, image.shape[0], cell):
        for x in range(0, image.shape[1], cell):
            idx = len(cells) + 1
            cells[idx] = (x, y, min(cell, image.shape[1]-x), min(cell, image.shape[0]-y))
            cv2.rectangle(marked, (x,y), (x+cell,y+cell), (170,170,170), 1)
            cv2.putText(marked, str(idx), (x+2,y+13), cv2.FONT_HERSHEY_SIMPLEX,
                        .36, (0,0,0), 3)
            cv2.putText(marked, str(idx), (x+2,y+13), cv2.FONT_HERSHEY_SIMPLEX,
                        .36, (255,255,255), 1)
    return marked, cells


def refine_from_tiles(record,client):
    """Choose an actual crop, avoiding precise coordinate guesses by the model."""
    image=read_image(config.PACKAGE_DIR.parent/record['source'])
    profile=ScreenProfile(image.shape[1::-1])
    radius=config.BUILDING_TILE_GRID_RADIUS
    step=config.BUILDING_TILE_GRID_STEP*profile.scale
    bw,bh=(round(d*profile.scale) for d in config.BUILDING_CROP_SIZE[record['label']])
    cx,cy=record['center']
    choices=[]
    for dy in range(-radius,radius+1):
        for dx in range(-radius,radius+1):
            x,y=round(cx+dx*step)-bw//2,round(cy+dy*step)-bh//2
            if x<0 or y<0 or x+bw>image.shape[1] or y+bh>round(config.ARMY_TOP*profile.scale):
                continue
            choices.append([x,y,bw,bh])
    columns=radius*2+1
    cw,ch=config.BUILDING_TILE_CELL_SIZE
    sheet=np.full((math.ceil(len(choices)/columns)*ch,columns*cw,3),24,np.uint8)
    for i,(x,y,w,h) in enumerate(choices):
        crop=image[y:y+h,x:x+w]
        ratio=min((cw-12)/w,(ch-40)/h)
        crop=cv2.resize(crop,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_NEAREST)
        px,py=i%columns*cw,i//columns*ch
        sheet[py+35:py+35+crop.shape[0],px+5:px+5+crop.shape[1]]=crop
        cv2.putText(sheet,str(i+1),(px+5,py+24),0,.65,(255,255,255),1)
    answer=client.read_json(sheet,
        'These numbered crops overlap in one real Clash of Clans screenshot. '
        'Choose the ONE crop that best centers the complete '+record['label']+' building, '
        'including roof and base, with minimal surrounding buildings. Reject Clan Castle, '
        'storages and defenses. Return ONLY JSON {"id":1,"label":"'+record['label']+'",'
        '"level":null}. Report the actual visible level, null if uncertain; '
        'if no crop contains this building return {"id":null}.')
    idx=answer.get('id')
    if idx is None:
        return None
    if type(idx) is not int or not 1<=idx<=len(choices) or answer.get('label')!=record['label']:
        raise ValueError('Invalid numbered crop selection.')
    x,y,w,h=choices[idx-1]
    return dict(record,roi=[x,y,w,h],center=[x+w//2,y+h//2],level=answer.get('level'),approved=False)


def discover(path, client, classes):
    image = read_image(path)
    profile = ScreenProfile(image.shape[1::-1])
    # The whole world viewport is retained; HUD is excluded from proposed crops.
    view = image[:round(config.ARMY_TOP*profile.scale)]
    marked, cells = numbered_grid(view, max(1,round(config.BUILDING_GRID_SIZE*profile.scale)))
    result = client.read_json(marked,
        'Locate Clash of Clans buildings in this screenshot. Numbered grid cells are provided. '
        'Find ONLY '+', '.join(classes)+'. AirDefense means the small cluster of upright '
        'black/red rockets, NOT archer/wizard towers, air sweepers or X-bows. '
        'TownHall means the main Town Hall, NOT Clan Castle. For each visible building '
        'return the cell containing its VISUAL CENTER (not shadow), its class and level. '
        'If a building is between cells choose its center cell. Do not invent hidden buildings. '
        'Return ONLY JSON {"buildings":[{"cell":1,"label":"AirDefense",'
        '"level":7}],"town_hall_level":9}. Use null for uncertain levels.')
    proposals = result.get('buildings')
    if not isinstance(proposals,list):
        raise ValueError('Building response must contain a buildings list.')
    records = []
    for proposal in proposals:
        label = proposal.get('label')
        idx = proposal.get('cell')
        if label not in classes or type(idx) is not int or idx not in cells:
            raise ValueError('Invalid building class or grid cell.')
        x,y,w,h = cells[idx]
        context_size = round(config.BUILDING_CONTEXT_SIZE*profile.scale)
        left = max(0,min(image.shape[1]-context_size,x+w//2-context_size//2))
        top = max(0,min(view.shape[0]-context_size,y+h//2-context_size//2))
        context = image[top:top+context_size,left:left+context_size]
        enlarged = cv2.resize(context,None,fx=3,fy=3,interpolation=cv2.INTER_NEAREST)
        fine, fine_cells = numbered_grid(enlarged,max(1,round(config.BUILDING_FINE_GRID_SIZE*profile.scale))*3)
        answer = client.read_json(fine,
            f'This is a magnified real Clash of Clans crop. Locate the {label} near the center. '
            'Each small grid cell is numbered. Return the cell at the visual center of that '
            'building (halfway between its highest structure and its base). '
            'AirDefense is upright rockets on a small platform; ignore other defenses. '
            'Return ONLY JSON {"cell":123,"label":"'+label+'","level":null}. '
            'If this building is absent or ambiguous return {"cell":null}.')
        cell = answer.get('cell')
        if cell is None:
            continue
        if type(cell) is not int or cell not in fine_cells or answer.get('label') != label:
            raise ValueError('Invalid fine building cell.')
        fx,fy,fw,fh = fine_cells[cell]
        cx,cy = left+round((fx+fw/2)/3),top+round((fy+fh/2)/3)
        bw,bh = (round(d*profile.scale) for d in config.BUILDING_CROP_SIZE[label])
        roi = [cx-bw//2,cy-bh//2,bw,bh]
        if roi[0]<0 or roi[1]<0 or roi[0]+bw>view.shape[1] or roi[1]+bh>view.shape[0]:
            continue
        if any(abs(cx-r['center'][0])<bw//2 and abs(cy-r['center'][1])<bh//2 for r in records):
            continue
        records.append(dict(label=label,level=answer.get('level'),center=[cx,cy],roi=roi,
                            source=path.resolve().relative_to(config.PACKAGE_DIR.parent).as_posix(),
                            source_size=list(profile.screen_size),approved=False))
    return dict(source=path.name,town_hall_level=result.get('town_hall_level'),buildings=records)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fixtures',type=Path,default=config.FIXTURE_DIR/'bases')
    parser.add_argument('--classes',nargs='+',choices=['AirDefense','TownHall'],default=['AirDefense'])
    parser.add_argument('--limit',type=int)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--scan-only',action='store_true')
    parser.add_argument('--refine-tiles',action='store_true',help='Refine proposed centers by choosing numbered actual crops.')
    parser.add_argument('--review-out',type=Path,help='Separate scoped sheet; preserves prior review numbers and image.')
    args=parser.parse_args(argv)
    paths=fixture_paths(args.fixtures)
    if not paths:
        raise ValueError('Tidak ada fixture base asli; tambahkan screenshot dahulu.')
    client=VisionClient()
    verify_vision(client,read_image(config.FIXTURE_DIR/'bases/base_001.png'))
    print('Image input verified.',flush=True)
    def work(path):
        result=discover(path,client,args.classes)
        if args.refine_tiles:
            refined=[refine_from_tiles(r,client) for r in result['buildings']]
            result['buildings']=[r for r in refined if r is not None]
        write_json(config.DEBUG_DIR/'building_candidates'/f'{path.stem}_{"_".join(args.classes)}.json',result)
        print(f'{path.name}: TH{result["town_hall_level"]}, {len(result["buildings"])} candidates',flush=True)
        return result
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results=list(pool.map(work,paths[:args.limit]))
    write_json(config.DEBUG_DIR/'building_candidates.json',dict(fixtures=results,approved=False))
    if not args.scan_only:
        prepare_candidates(results,client,classes=args.classes,review_path=args.review_out)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
