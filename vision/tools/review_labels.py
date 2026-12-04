"""One numbered contact sheet and explicit approval of generated templates."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import sys

import cv2
import numpy as np

from core.contracts import ScreenProfile

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vision import config
from vision.building_approval import building_signature,bind_review_manifest,read_review_manifest
from vision.tools.auto_army import save_png, validate_unit
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json


def load_labels(directory: Path) -> dict:
    path = directory / config.LABELS_NAME
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else dict(version=1, approved=False, templates=[])


def replace_records(directory: Path, records: list[dict], origins: set[str]) -> None:
    labels = load_labels(directory)
    labels["templates"] = [r for r in labels["templates"] if r.get("origin") not in origins] + records
    labels["approved"] = False
    labels.pop("review_sha256", None)
    write_json(directory / config.LABELS_NAME, labels)


def render_review(directory: Path, target: Path) -> dict:
    labels = load_labels(directory)
    # Import existing manually cropped templates without modifying their bytes.
    manifest = directory / config.MANIFEST_NAME
    if manifest.exists():
        manual = json.loads(manifest.read_text(encoding="utf-8"))["templates"]
        seen = {r["path"] for r in labels["templates"]}
        for record in manual:
            if record["path"] not in seen and record["category"] in {"troop","spell","hero","siege","clan_castle"}:
                labels["templates"].append(dict(record, approved=True, origin="manual"))
    armies = [r for r in labels["templates"] if r["category"] in {"troop","spell","hero","siege","clan_castle"}]
    armies.sort(key=lambda r: (r["label"], r.get("origin") != "manual", r["name"]))
    cells = [[r] for r in armies]
    for digit in "0123456789":
        cells.append([r for r in labels["templates"] if r["category"].endswith("digit") and r["label"]==digit])
    cw,ch = config.REVIEW_CELL_SIZE
    columns = config.REVIEW_COLUMNS
    header = config.REVIEW_HEADER_HEIGHT
    sheet = np.full((header+math.ceil(len(cells)/columns)*ch, columns*cw, 3), (28,30,34), np.uint8)
    cv2.putText(sheet, "LABEL REVIEW - AI guesses / pending approval", (20,30), cv2.FONT_HERSHEY_SIMPLEX, .8, (240,240,240), 2)
    cv2.putText(sheet, "Reply ok, or give wrong cell numbers + corrected names. Manual PEKKA is preserved.", (20,60), cv2.FONT_HERSHEY_SIMPLEX, .51, (180,200,220), 1)
    for idx,records in enumerate(cells,1):
        x = ((idx-1)%columns)*cw
        y = header+((idx-1)//columns)*ch
        cv2.rectangle(sheet,(x+5,y+5),(x+cw-5,y+ch-5),(65,70,80),1)
        if not records:
            cv2.putText(sheet,f"#{idx} MISSING",(x+14,y+25),cv2.FONT_HERSHEY_SIMPLEX,.6,(0,0,255),1)
            continue
        label = records[0]["label"]
        kind = records[0]["category"]
        if kind.endswith("digit"):
            kind = "digit (loot / count)"
        elif records[0].get("origin")=="manual":
            kind += " - manual"
        cv2.putText(sheet,f"#{idx} {label}",(x+14,y+26),cv2.FONT_HERSHEY_SIMPLEX,.57,(100,230,255),1)
        cv2.putText(sheet,kind,(x+14,y+48),cv2.FONT_HERSHEY_SIMPLEX,.43,(190,200,210),1)
        for j,record in enumerate(records):
            record["review_id"] = idx
            actual = read_image(directory / record["path"])
            record["sha256"] = hashlib.sha256((directory / record["path"]).read_bytes()).hexdigest()
            # Display transforms are for the contact sheet only; templates stay
            # genuine unaltered screenshot crops (apart from scale normalization).
            maxw = (cw-32)//len(records)
            ratio = min(maxw/actual.shape[1],100/actual.shape[0])
            shown = cv2.resize(actual,(max(1,round(actual.shape[1]*ratio)),max(1,round(actual.shape[0]*ratio))),interpolation=cv2.INTER_NEAREST)
            px=x+16+j*maxw+(maxw-shown.shape[1])//2
            py=y+65
            sheet[py:py+shown.shape[0],px:px+shown.shape[1]]=shown
    save_png(target,sheet)
    labels["review_sha256"] = hashlib.sha256(target.read_bytes()).hexdigest()
    labels["review_image"] = target.name
    write_json(directory/config.LABELS_NAME,labels)
    return labels


def approve(directory: Path, corrections: dict[int, str] | None = None, review_path: Path | None = None) -> dict:
    labels = load_labels(directory)
    review_path = review_path or config.DEBUG_DIR / "labels_review.png"
    if not labels.get("review_sha256") or hashlib.sha256(review_path.read_bytes()).hexdigest() != labels["review_sha256"]:
        raise ValueError("Review image is missing or changed; render and review it again.")
    corrections = corrections or {}
    ids = {r.get("review_id") for r in labels["templates"]}
    if set(corrections)-ids:
        raise ValueError("Unknown review cell number.")
    for record in labels["templates"]:
        if record.get('origin')=='auto_buildings':
            continue
        path = directory / record["path"]
        if hashlib.sha256(path.read_bytes()).hexdigest()!=record.get("sha256"):
            raise ValueError("Template changed after review: " + record["path"])
        corrected = corrections.get(record.get("review_id"))
        if corrected is not None:
            if record["category"].endswith("digit"):
                if len(corrected)!=1 or corrected not in "0123456789":
                    raise ValueError("Digit correction must be 0-9.")
            else:
                validate_unit(dict(name=corrected,kind=record["category"]))
            record["label"] = corrected
        record["approved"] = True
    labels["approved"] = True
    write_json(directory/config.LABELS_NAME,labels)
    return labels


def preserve_building_review(directory: Path) -> None:
    """Freeze legacy truth before adding another independently reviewed class."""
    labels = load_labels(directory)
    review = labels.get('building_review', {})
    if review and review.get('truth_file', config.BUILDING_TRUTH_NAME) == config.BUILDING_TRUTH_NAME:
        path = directory/config.BUILDING_TRUTH_NAME
        if hashlib.sha256(path.read_bytes()).hexdigest() != review.get('truth_sha256'):
            raise ValueError('Building truth changed after review.')
        snapshot = directory/'buildings_truth_ad_review.json'
        snapshot.write_bytes(path.read_bytes())
        review['truth_file'] = snapshot.name
        review['record_ids'] = [r['building_review_id'] for r in labels['templates']
                                if r.get('origin') == 'auto_buildings']
        write_json(directory/config.LABELS_NAME, labels)


def render_building_review(directory: Path, target: Path, classes=None, record_ids=None) -> dict:
    """One scoped sheet: templates, surrounding context, and every truth proposal."""
    labels=load_labels(directory)
    records=[r for r in labels['templates'] if r.get('origin')=='auto_buildings']
    if classes:
        records=[r for r in records if r['label'] in classes]
    if record_ids is not None:
        records=[r for r in records if r.get('building_review_id') in record_ids]
    truth_path=directory/config.BUILDING_TRUTH_NAME
    truth=json.loads(truth_path.read_text(encoding='utf-8'))
    if classes or record_ids is not None:
        truth=dict(truth,fixtures=[dict(f,buildings=[r for r in f['buildings'] if not classes or r['label'] in classes])
                                  for f in truth['fixtures']])
        if record_ids is not None:
            truth['fixtures']=[dict(f,buildings=[c for c in f['buildings']
                if any(c['source']==r['source'] and c['roi']==r['roi'] for r in records)])
                for f in truth['fixtures']]
        truth['fixtures']=[f for f in truth['fixtures'] if f['buildings']]
        truth_path=directory/f'{target.stem}_truth.json'
        write_json(truth_path,truth)
    next_id=max((r.get('building_review_id',0) for r in labels['templates']),default=0)+1
    columns,cw,ch=3,480,280
    height=90+math.ceil(len(records)/columns)*ch+math.ceil(len(truth['fixtures'])/columns)*300
    sheet=np.full((height,columns*cw,3),24,np.uint8)
    cv2.putText(sheet,'BUILDING REVIEW - pending explicit user approval',(15,30),0,.8,(255,255,255),2)
    cv2.putText(sheet,'Templates + source context. Bottom: candidate positions (not exhaustive ground truth).',(15,62),0,.53,(180,210,240),1)
    for i,record in enumerate(records,1):
        if 'building_review_id' not in record:
            record['building_review_id']=next_id
            next_id+=1
        path=directory/record['path']
        record['sha256']=hashlib.sha256(path.read_bytes()).hexdigest()
        signature=building_signature(record)
        if record.get('approved_signature') != signature:
            record['approved']=False
        x,y=(i-1)%columns*cw,90+(i-1)//columns*ch
        proposed=' (proposal)' if record.get('level_origin')=='llm_proposal' else ''
        cv2.putText(sheet,f'#{record["building_review_id"]} {record["label"]} L{record.get("level")}{proposed}',(x+8,y+24),0,.6,(90,230,255),1)
        cv2.putText(sheet,Path(record['source']).name,(x+8,y+48),0,.5,(210,210,210),1)
        crop=read_image(path)
        ratio=min(130/crop.shape[1],175/crop.shape[0])
        crop=cv2.resize(crop,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_NEAREST)
        sheet[y+70:y+70+crop.shape[0],x+8:x+8+crop.shape[1]]=crop
        source=read_image(config.PACKAGE_DIR.parent/record['source'])
        a,b,w,h=record['roi']
        pad=round(65*ScreenProfile(tuple(record['source_size'])).scale)
        left,top=max(0,a-pad),max(0,b-pad)
        right,bottom=min(source.shape[1],a+w+pad),min(source.shape[0],b+h+pad)
        context=source[top:bottom,left:right].copy()
        cv2.rectangle(context,(a-left,b-top),(a+w-left,b+h-top),(0,255,255),2)
        ratio=min(300/context.shape[1],210/context.shape[0])
        context=cv2.resize(context,None,fx=ratio,fy=ratio,interpolation=cv2.INTER_AREA)
        sheet[y+62:y+62+context.shape[0],x+160:x+160+context.shape[1]]=context
    start=90+math.ceil(len(records)/columns)*ch
    for i,fixture in enumerate(truth['fixtures']):
        x,y=i%columns*cw,start+i//columns*300
        source=read_image(config.FIXTURE_DIR/'bases'/fixture['source'])
        for j,record in enumerate(fixture['buildings'],1):
            a,b,w,h=record['roi']
            cv2.rectangle(source,(a,b),(a+w,b+h),(0,255,255),3)
            cv2.putText(source,str(j),(a,b-5),0,1,(0,255,255),2)
        cv2.putText(sheet,fixture['source']+' - proposals only',(x+8,y+23),0,.5,(255,255,255),1)
        source=cv2.resize(source,(480,216),interpolation=cv2.INTER_AREA)
        sheet[y+35:y+251,x:x+480]=source
    save_png(target,sheet,compression=config.BUILDING_REVIEW_PNG_COMPRESSION)
    review=dict(image=target.name,sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                truth_sha256=hashlib.sha256(truth_path.read_bytes()).hexdigest(),approved=False,
                truth_file=truth_path.name,record_ids=[r['building_review_id'] for r in records])
    bind_review_manifest(directory,review,records)
    if classes or record_ids is not None:
        labels.setdefault('building_reviews',{})[target.name]=review
    else:
        previous=labels.get('building_review')
        if previous and previous['image']!=target.name:
            labels.setdefault('building_reviews',{})[previous['image']]=previous
        labels['building_review']=review
    write_json(directory/config.LABELS_NAME,labels)
    return labels


def approve_buildings(directory: Path, corrections=None, review_path=None, levels=None):
    labels=load_labels(directory)
    path=review_path or config.DEBUG_DIR/'buildings_review.png'
    primary=labels.get('building_review',{})
    review=primary if primary.get('image')==path.name else labels.get('building_reviews',{}).get(path.name,{})
    if review.get('image')!=path.name:
        raise ValueError('Unknown building review image.')
    manifest=read_review_manifest(directory,review)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=review.get('sha256'):
        raise ValueError('Building review image missing or changed.')
    truth_path=directory/review.get('truth_file',config.BUILDING_TRUTH_NAME)
    if hashlib.sha256(truth_path.read_bytes()).hexdigest()!=review.get('truth_sha256'):
        raise ValueError('Building truth changed after review.')
    records=[r for r in labels['templates'] if r.get('origin')=='auto_buildings']
    if 'record_ids' in review:
        records=[r for r in records if r.get('building_review_id') in review['record_ids']]
    ids=[str(r['building_review_id']) for r in records]
    if len(ids)!=len(set(ids)) or set(ids)!=set(manifest['signatures']):
        raise ValueError('Building review records missing or duplicated.')
    corrections=corrections or {}
    levels=levels or {}
    if set(corrections)-{r['building_review_id'] for r in records}:
        raise ValueError('Unknown building review number.')
    if set(levels)-{r['building_review_id'] for r in records}:
        raise ValueError('Unknown building level review number.')
    for record in records:
        if hashlib.sha256((directory/record['path']).read_bytes()).hexdigest()!=record.get('sha256'):
            raise ValueError('Building template changed after review.')
        if manifest['signatures'][str(record['building_review_id'])] != building_signature(record):
            raise ValueError('Building identity changed after review.')
        label=corrections.get(record['building_review_id'],record['label'])
        if label not in {'AirDefense','TownHall','reject'}:
            raise ValueError('Building correction must be AirDefense, TownHall or reject.')
        if record['building_review_id'] in levels:
            level=levels[record['building_review_id']]
            if label!='TownHall' or type(level) is not int or level not in (9,10,11):
                raise ValueError('User Town Hall level must be 9, 10 or 11.')
    for record in records:
        label=corrections.get(record['building_review_id'],record['label'])
        record['approved']=label!='reject'
        if label!='reject':
            record['label']=label
            record['category']='defense' if label=='AirDefense' else 'town_hall'
            if record['building_review_id'] in levels:
                record['level']=levels[record['building_review_id']]
                record['level_origin']='user'
            record['approved_signature']=building_signature(record)
    # Global legacy approval is untouched: building approval is a separate scope.
    review['approved']=True
    if levels:
        review['user_levels']={str(key):value for key,value in levels.items()}
    # Snapshot bytes remain immutable, so other pending approvals stay valid.
    canonical_path=directory/config.BUILDING_TRUTH_NAME
    truth=json.loads(canonical_path.read_text(encoding='utf-8'))
    for fixture in truth['fixtures']:
        for candidate in fixture['buildings']:
            match=next((r for r in records if any(m['source']==candidate['source'] and m['roi']==candidate['roi']
                        for m in r.get('members',[r]))),None)
            if not match:
                continue
            candidate['approved']=bool(match['approved'])
            if match and match['approved']:
                candidate['label']=match['label']
                candidate['level']=match.get('level')
                if match.get('level_origin')=='user':
                    candidate['level_origin']='user'
    truth['approved']=all(c.get('approved',False) for f in truth['fixtures'] for c in f['buildings'])
    write_json(canonical_path,truth)
    write_json(directory/config.LABELS_NAME,labels)
    return labels


def holdout_annotations(data):
    return [dict(source=f['source'],complete=f['complete'],
                 buildings=[dict(label=c['label'],center=c['center']) for c in f['buildings']])
            for f in data['fixtures']]


def prepare_holdout_review(directory: Path, image_dir: Path):
    """Bind existing numbered overlays and annotations; never approve templates."""
    from vision.building_approval import immutable_file
    path=directory/'buildings_holdout_provisional.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    images={f'{Path(f["source"]).stem}_holdout_review.png':None for f in data['fixtures']}
    for name in images:
        images[name]=hashlib.sha256((image_dir/name).read_bytes()).hexdigest()
    manifest=dict(fixtures=holdout_annotations(data),images=images)
    encoded=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    relative,digest=immutable_file(directory,'holdout',encoded)
    same=data.get('review',{}).get('manifest_sha256')==digest
    previously_approved=bool(same and data.get('review',{}).get('approved'))
    data['review']=dict(manifest_file=relative,manifest_sha256=digest,approved=previously_approved)
    if not same:
        data['approved']=False
        for fixture in data['fixtures']:
            fixture['user_approved']=False
            for candidate in fixture['buildings']:
                candidate['approved']=False
    write_json(path,data)


def read_holdout_manifest(directory: Path, data, image_dir: Path):
    review=data.get('review',{})
    if not review.get('manifest_file'):
        raise ValueError('Holdout review manifest is missing.')
    path=(directory/review['manifest_file']).resolve()
    if not path.is_relative_to(directory.resolve()):
        raise ValueError('Holdout manifest outside template directory.')
    raw=path.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=review['manifest_sha256']:
        raise ValueError('Holdout review manifest changed.')
    manifest=json.loads(raw)
    if manifest['fixtures']!=holdout_annotations(data):
        raise ValueError('Holdout annotations changed after review.')
    for name,digest in manifest['images'].items():
        if hashlib.sha256((image_dir/name).read_bytes()).hexdigest()!=digest:
            raise ValueError('Holdout overlay changed after review.')
    return manifest


def approve_holdout(directory: Path, image_dir: Path):
    path=directory/'buildings_holdout_provisional.json'
    data=json.loads(path.read_text(encoding='utf-8'))
    read_holdout_manifest(directory,data,image_dir)
    review=data['review']
    data['approved']=True
    data['annotation_origin']='user_confirmed_visual_annotations'
    review['approved']=True
    for fixture in data['fixtures']:
        fixture['user_approved']=True
        for candidate in fixture['buildings']:
            candidate['approved']=True
    write_json(path,data)
    return data


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--templates",type=Path,default=config.TEMPLATE_DIR)
    parser.add_argument("--out",type=Path,default=config.DEBUG_DIR/"labels_review.png")
    parser.add_argument("--approve",action="store_true",help="Use ONLY after user explicitly approves the displayed sheet.")
    parser.add_argument("--buildings",action="store_true",help="Review/approve the independent building scope.")
    parser.add_argument("--correct",action="append",default=[],metavar="NUMBER=NAME")
    parser.add_argument('--level',action='append',default=[],metavar='NUMBER=LEVEL',help='Explicit user-confirmed Town Hall levels.')
    parser.add_argument('--prepare-holdout-review',action='store_true')
    parser.add_argument('--approve-holdout',action='store_true')
    args=parser.parse_args(argv)
    if args.prepare_holdout_review:
        prepare_holdout_review(args.templates,config.DEBUG_DIR)
        return 0
    if args.approve_holdout:
        approve_holdout(args.templates,config.DEBUG_DIR)
        return 0
    if args.approve:
        corrections={int(item.split("=",1)[0]):item.split("=",1)[1] for item in args.correct}
        if args.buildings:
            levels={int(item.split('=',1)[0]):int(item.split('=',1)[1]) for item in args.level}
            approve_buildings(args.templates,corrections,None if args.out==config.DEBUG_DIR/'labels_review.png' else args.out,levels)
        else:
            approve(args.templates,corrections,args.out)
    else:
        if args.buildings:
            render_building_review(args.templates,config.DEBUG_DIR/'buildings_review.png' if args.out==config.DEBUG_DIR/'labels_review.png' else args.out)
        else:
            render_review(args.templates,args.out)
    return 0


if __name__=="__main__":
    raise SystemExit(main())
