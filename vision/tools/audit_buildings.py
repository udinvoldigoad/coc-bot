"""Offline building audit; distinguish approved proposals from provisional truth."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time

import cv2
import numpy as np

from core.contracts import ScreenProfile
from vision import Vision, config
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json


def score_centers(detections, centers, tolerance):
    """One-to-one nearest pairing; unmatched detections are false positives."""
    pairs=sorted(((sum((a-b)**2 for a,b in zip(d.bbox.center,c)),i,j)
                  for i,d in enumerate(detections) for j,c in enumerate(centers)))
    used_d,used_c=set(),set()
    for distance,i,j in pairs:
        if distance<=tolerance**2 and i not in used_d and j not in used_c:
            used_d.add(i)
            used_c.add(j)
    return dict(tp=len(used_c),fp=len(detections)-len(used_d),fn=len(centers)-len(used_c))


def timed(call, repeats=5):
    call()
    samples=[]
    for _ in range(repeats):
        start=time.perf_counter()
        call()
        samples.append(time.perf_counter()-start)
    return statistics.median(samples)


def false_negative_candidates(matcher,image,profile,detections,centers):
    """Local best correlations for diagnostics only, never runtime detections."""
    tolerance=config.BUILDING_EVAL_CENTER_TOLERANCE*profile.scale
    gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
    sample=config.BUILDING_MATCH_DOWNSAMPLE
    failures=[]
    for center in centers:
        if any(sum((a-b)**2 for a,b in zip(d.bbox.center,center))<=tolerance**2 for d in detections):
            continue
        best=None
        for idx,(label,patch,threshold) in enumerate(matcher._scaled(tuple(profile.template_scales()))):
            if label!='AirDefense':
                continue
            h,w=patch.shape
            cx,cy=center
            x=max(0,int(cx-tolerance-w/sample/2))
            y=max(0,int(cy-tolerance-h/sample/2))
            right=min(image.shape[1],int(cx+tolerance+w/sample/2)+1)
            bottom=min(image.shape[0],int(cy+tolerance+h/sample/2)+1)
            view=cv2.resize(gray[y:bottom,x:right],None,fx=sample,fy=sample,interpolation=cv2.INTER_AREA)
            if view.shape[0]<h or view.shape[1]<w:
                continue
            scores=cv2.matchTemplate(view,patch,cv2.TM_CCOEFF_NORMED)
            ys,xs=np.indices(scores.shape)
            valid=(x+(xs+w/2)/sample-cx)**2+(y+(ys+h/2)/sample-cy)**2<=tolerance**2
            if not valid.any():
                continue
            scores=np.where(valid,scores,-np.inf)
            py,px=np.unravel_index(np.argmax(scores),scores.shape)
            score=float(scores[py,px])
            if best is None or score>best['score']:
                best=dict(score=score,threshold=threshold,scaled_template_index=idx,
                          bbox=[x+round(px/sample),y+round(py/sample),round(w/sample),round(h/sample)])
        failures.append(dict(center=center,best_local_candidate=best))
    return failures


def audit(directory: Path = config.TEMPLATE_DIR):
    vision=Vision(directory)
    labels=json.loads((directory/config.LABELS_NAME).read_text())
    # Use exactly the accepted runtime records, including byte/hash validation;
    # a TownHall source must never become a training source for AirDefense.
    ad_records=[r for r in vision.buildings.records if r['label']=='AirDefense']
    source_names={Path(r['source']).name for r in ad_records}
    approved=json.loads((directory/config.BUILDING_TRUTH_NAME).read_text())
    provisional=json.loads((directory/'buildings_holdout_provisional.json').read_text())
    rows=[]
    # Complete provisional annotations supersede incomplete crop proposals;
    # never count a fixture twice when adding pending templates from it.
    fixtures={f['source']:f for f in approved['fixtures']}
    fixtures.update({f['source']:f for f in provisional['fixtures']})
    for fixture in fixtures.values():
        name=fixture['source']
        image=read_image(config.FIXTURE_DIR/'bases'/name)
        base=vision.analyze_base(image)
        centers=[r['center'] for r in fixture['buildings'] if r['label']=='AirDefense']
        metrics=score_centers(base.defenses,centers,config.BUILDING_EVAL_CENTER_TOLERANCE)
        rows.append(dict(source=name,template_source=name in source_names,
                         complete=fixture.get('complete',False),
                         user_approved=fixture.get('user_approved',name in source_names),
                         unmatched_detection_meaning='false positive' if fixture.get('complete') else
                         'unmatched proposal; incomplete truth cannot establish a false positive',
                         false_negatives=false_negative_candidates(vision.buildings,image,
                             ScreenProfile(image.shape[1::-1]),base.defenses,centers),
                         **metrics,detections=[asdict(d) for d in base.defenses]))
    # A TH-only proposal fixture has no exhaustive AD annotation; do not count
    # its unmatched AD detections as false positives in the holdout aggregate.
    held=[r for r in rows if not r['template_source'] and r['complete']]
    totals={key:sum(r[key] for r in held) for key in ('tp','fp','fn')}
    tp,fp,fn=(totals[k] for k in ('tp','fp','fn'))
    totals.update(precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                  status='provisional visual annotations; NOT user-approved ground truth')
    image=read_image(config.FIXTURE_DIR/'bases/base_001.png')
    baseline=Vision(directory)
    baseline.buildings.templates=[]
    before=timed(lambda:baseline.analyze_base(image))
    after=timed(lambda:vision.analyze_base(image))
    center=vision.analyze_base(image).core_center
    match=timed(lambda:vision.buildings.find(image,ScreenProfile(image.shape[1::-1]),center))
    return dict(center_tolerance_reference_px=config.BUILDING_EVAL_CENTER_TOLERANCE,
                approved_template_count=len(vision.buildings.templates),fixtures=rows,
                approved_ad_template_count=len(ad_records),ad_template_sources=sorted(source_names),
                holdout_fixture_sources=[r['source'] for r in held],
                holdout_provisional=totals,
                timing_seconds=dict(before=before,after=after,delta=after-before,matcher=match),
                limitations=['Source annotations are approved candidates, not an exhaustive census.',
                             'Holdout annotations are agent visual audit only; user validation pending.',
                             ('Town Hall templates are available as pending proposals; runtime TH accuracy is not measured.'
                              if any(r.get('label')=='TownHall' and not r.get('approved') for r in labels['templates'])
                              else 'Runtime Town Hall accuracy is not measured by this AirDefense audit.')])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=config.PACKAGE_DIR/'buildings_audit.json')
    args=parser.parse_args(argv)
    result=audit()
    write_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='fixtures'},indent=2))


if __name__=='__main__':
    main()
