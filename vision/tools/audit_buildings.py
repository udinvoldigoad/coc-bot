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


def benchmark_catalog(vision,baseline,image):
    """One paired snapshot; constructors excluded, alternate before/after order."""
    before=lambda:baseline.analyze_base(image)
    after=lambda:vision.analyze_base(image)
    before()
    after()
    rounds=[]
    for turn in range(config.BUILDING_BENCHMARK_ROUNDS):
        samples={'before':[],'after':[]}
        for sample in range(config.BUILDING_BENCHMARK_SAMPLES):
            pair=[('before',before),('after',after)]
            if (turn+sample)%2:
                pair.reverse()
            for name,call in pair:
                start=time.perf_counter()
                call()
                samples[name].append(time.perf_counter()-start)
        b,a=statistics.median(samples['before']),statistics.median(samples['after'])
        rounds.append(dict(samples=samples,before=b,after=a,delta=a-b))
    b=statistics.median([v for r in rounds for v in r['samples']['before']])
    a=statistics.median([v for r in rounds for v in r['samples']['after']])
    center=vision.analyze_base(image).core_center
    matcher=timed(lambda:vision.buildings.find(image,ScreenProfile(image.shape[1::-1]),center))
    return dict(before=b,after=a,delta=a-b,matcher=matcher,rounds=rounds,
                method='paired alternating order, one warmup per mode; same run only',
                before_mode='same Vision with building matcher disabled',
                after_mode='all currently approved building templates enabled',
                active_templates=len(vision.buildings.templates))


def summarize(rows):
    totals={key:sum(r[key] for r in rows) for key in ('tp','fp','fn')}
    tp,fp,fn=(totals[k] for k in ('tp','fp','fn'))
    return dict(totals,precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                fixture_sources=[r['source'] for r in rows],
                status='user-approved complete annotations')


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


def audit(directory: Path = config.TEMPLATE_DIR, include_timing=True, include_diagnostics=True):
    vision=Vision(directory)
    # Use exactly the accepted runtime records, including byte/hash validation;
    # a TownHall source must never become a training source for AirDefense.
    ad_records=[r for r in vision.buildings.records if r['label']=='AirDefense']
    source_names={Path(r['source']).name for r in ad_records}
    th_sources={Path(r['source']).name for r in vision.buildings.records if r['label']=='TownHall'}
    approved=json.loads((directory/config.BUILDING_TRUTH_NAME).read_text())
    provisional=json.loads((directory/'buildings_holdout_provisional.json').read_text())
    if provisional.get('approved'):
        from vision.tools.review_labels import read_holdout_manifest
        read_holdout_manifest(directory,provisional,config.DEBUG_DIR)
        if not provisional.get('review',{}).get('approved'):
            raise ValueError('Holdout annotations lack explicit review approval.')
    rows=[]
    town_results=[]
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
                             ScreenProfile(image.shape[1::-1]),base.defenses,centers) if include_diagnostics else [],
                         **metrics,detections=[asdict(d) for d in base.defenses]))
        known=next((c for f in approved['fixtures'] if f['source']==name for c in f['buildings']
                    if c['label']=='TownHall' and c.get('approved') and c.get('level_origin')=='user'),None)
        if known:
            expected=f'TownHall{known["level"]}'
            found=base.town_hall
            near=bool(found and sum((a-b)**2 for a,b in zip(found.bbox.center,known['center']))
                      <=config.BUILDING_EVAL_CENTER_TOLERANCE**2)
            town_results.append(dict(source=name,expected_label=expected,template_source=name in th_sources,
                                     detection=asdict(found) if found else None,
                                     position_correct=near,correct=bool(near and found.label==expected)))
    # A TH-only proposal fixture has no exhaustive AD annotation; do not count
    # its unmatched AD detections as false positives in the holdout aggregate.
    held=[r for r in rows if not r['template_source'] and r['complete'] and r['user_approved']]
    training=[r for r in rows if r['template_source'] and r['complete'] and r['user_approved']]
    partial=[r for r in rows if r['template_source'] and not r['complete']]
    image=read_image(config.FIXTURE_DIR/'bases/base_001.png')
    baseline=Vision(directory)
    baseline.buildings.templates=[]
    timing=benchmark_catalog(vision,baseline,image) if include_timing else None
    return dict(center_tolerance_reference_px=config.BUILDING_EVAL_CENTER_TOLERANCE,
                approved_template_count=len(vision.buildings.templates),fixtures=rows,
                approved_ad_template_count=len(ad_records),ad_template_sources=sorted(source_names),
                holdout_fixture_sources=[r['source'] for r in held],
                holdout=summarize(held),in_sample_complete=summarize(training),
                in_sample_candidates=dict(fixture_sources=[r['source'] for r in partial],
                    matched=sum(r['tp'] for r in partial),missed=sum(r['fn'] for r in partial),
                    unmatched_detections=sum(r['fp'] for r in partial),
                    status='approved candidates only; unmatched detections are not confirmed false positives'),
                town_hall=dict(fixtures=town_results,total=len(town_results),
                    correct=sum(r['correct'] for r in town_results),
                    accuracy=sum(r['correct'] for r in town_results)/len(town_results) if town_results else None,
                    independent_fixtures=[r['source'] for r in town_results if not r['template_source']]),
                timing_seconds=timing,
                limitations=['One remaining independent AD fixture is too small for a broad generalization claim.',
                             'Complete in-sample AD fixtures and TH template-source fixtures are training data, not independent validation.',
                             'Other AD source annotations are approved candidates, not an exhaustive census.',
                             'User TH labels are evaluated only where explicitly confirmed; unlabelled fixtures have no TH accuracy score.'],
                proposed_next_annotations='Annotate all visible AD and TH level/center in existing base_008, base_009 and base_012; do not create templates from them before held-out evaluation.')


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=config.PACKAGE_DIR/'buildings_audit.json')
    args=parser.parse_args(argv)
    result=audit()
    write_json(args.out,result)
    print(json.dumps({k:v for k,v in result.items() if k!='fixtures'},indent=2))


if __name__=='__main__':
    main()
