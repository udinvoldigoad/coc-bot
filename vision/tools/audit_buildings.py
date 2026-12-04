"""Offline building audit; distinguish approved proposals from provisional truth."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import statistics
import time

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


def audit():
    vision=Vision()
    labels=json.loads((config.TEMPLATE_DIR/config.LABELS_NAME).read_text())
    source_names={Path(r['source']).name for r in labels['templates']
                  if r.get('origin')=='auto_buildings' and r.get('approved')}
    approved=json.loads((config.TEMPLATE_DIR/config.BUILDING_TRUTH_NAME).read_text())
    provisional=json.loads((config.TEMPLATE_DIR/'buildings_holdout_provisional.json').read_text())
    rows=[]
    for fixture in approved['fixtures']+provisional['fixtures']:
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
                         **metrics,detections=[asdict(d) for d in base.defenses]))
    held=[r for r in rows if not r['template_source']]
    totals={key:sum(r[key] for r in held) for key in ('tp','fp','fn')}
    tp,fp,fn=(totals[k] for k in ('tp','fp','fn'))
    totals.update(precision=tp/(tp+fp) if tp+fp else None,recall=tp/(tp+fn) if tp+fn else None,
                  status='provisional visual annotations; NOT user-approved ground truth')
    image=read_image(config.FIXTURE_DIR/'bases/base_001.png')
    baseline=Vision()
    baseline.buildings.templates=[]
    before=timed(lambda:baseline.analyze_base(image))
    after=timed(lambda:vision.analyze_base(image))
    center=vision.analyze_base(image).core_center
    match=timed(lambda:vision.buildings.find(image,ScreenProfile(image.shape[1::-1]),center))
    return dict(center_tolerance_reference_px=config.BUILDING_EVAL_CENTER_TOLERANCE,
                approved_template_count=len(vision.buildings.templates),fixtures=rows,
                holdout_provisional=totals,
                timing_seconds=dict(before=before,after=after,delta=after-before,matcher=match),
                limitations=['Source annotations are approved candidates, not an exhaustive census.',
                             'Holdout annotations are agent visual audit only; user validation pending.',
                             'Town Hall templates unavailable; TH accuracy cannot be measured.'])


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=config.PACKAGE_DIR/'buildings_audit.json')
    args=parser.parse_args(argv)
    result=audit()
    write_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='fixtures'},indent=2))


if __name__=='__main__':
    main()
