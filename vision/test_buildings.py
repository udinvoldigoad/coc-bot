"""Real screenshot building regressions; approvals below exist only in tmp_path."""

import hashlib
import json
import statistics
import time
import shutil

import cv2
import pytest

from core.contracts import ScreenProfile
from vision import Vision,config
from vision.buildings import BuildingMatcher
from vision.building_approval import building_signature
from vision.tools.auto_army import save_png
from vision.tools.auto_buildings import numbered_grid,prepare_candidates
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json
from vision.tools.review_labels import approve_buildings,render_building_review,load_labels
from vision.tools.review_labels import preserve_building_review


def approved_production_count():
    return sum(r.get('origin')=='auto_buildings' and r.get('approved') is True
               for r in load_labels(config.TEMPLATE_DIR)['templates'])


@pytest.fixture
def buildings(tmp_path):
    image=read_image(config.FIXTURE_DIR/'bases/base_001.png')
    records=[]
    for label,roi,level in [('AirDefense',(952,396,46,58),7),('TownHall',(1147,455,109,103),9)]:
        x,y,w,h=roi
        path=tmp_path/f'{label}.png'
        save_png(path,image[y:y+h,x:x+w])
        records.append(dict(name=label,label=label,level=level,path=path.name,
                            source='tests/fixtures/bases/base_001.png',source_size=[2400,1080],roi=list(roi),
                            category='defense' if label=='AirDefense' else 'town_hall',
                            origin='auto_buildings',approved=False,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
    write_json(tmp_path/config.LABELS_NAME,dict(approved=True,templates=records))
    write_json(tmp_path/config.BUILDING_TRUTH_NAME,dict(approved=False,fixtures=[dict(source='base_001.png',complete=False,buildings=records)]))
    return tmp_path,image


def approve_test_buildings(directory):
    sheet=directory/'review.png'
    render_building_review(directory,sheet)
    approve_buildings(directory,review_path=sheet)


def test_pending_buildings_fail_closed_without_disabling_army(buildings):
    directory,image=buildings
    assert load_labels(directory)['approved'] is True
    base=Vision(directory).analyze_base(image)
    assert base.town_hall is None and base.defenses==[]
    approve_test_buildings(directory)
    base=Vision(directory).analyze_base(image)
    assert base.town_hall is not None
    assert abs(base.town_hall.bbox.center[0]-1201)<4
    assert any(abs(d.bbox.center[0]-975)<4 and abs(d.bbox.center[1]-425)<4 for d in base.defenses)
    assert all(d.bbox.y+d.bbox.h<=config.ARMY_TOP for d in base.defenses+[base.town_hall])


def test_buildings_multiscale_from_real_image_and_missing_boundary(buildings):
    directory,image=buildings
    approve_test_buildings(directory)
    matcher=BuildingMatcher(directory)
    assert matcher.find(image,ScreenProfile((2400,1080)),None)==(None,[])
    small=cv2.resize(image,(1200,540),interpolation=cv2.INTER_AREA)
    town,defenses=matcher.find(small,ScreenProfile((1200,540)),(600,240))
    assert town is not None and defenses
    assert abs(town.bbox.center[0]-600)<4


def test_building_approval_checks_review_truth_and_png_hashes(buildings):
    directory,_=buildings
    sheet=directory/'review.png'
    render_building_review(directory,sheet)
    truth=directory/load_labels(directory)['building_review']['truth_file']
    original_truth=truth.read_bytes()
    truth.write_bytes(original_truth+b' ')
    with pytest.raises(ValueError,match='truth changed'):
        approve_buildings(directory,review_path=sheet)
    truth.write_bytes(original_truth)
    render_building_review(directory,sheet)
    path=directory/'AirDefense.png'
    path.write_bytes((directory/'TownHall.png').read_bytes())
    with pytest.raises(ValueError,match='template changed'):
        approve_buildings(directory,review_path=sheet)
    # Runtime also rejects a changed image after an approved catalog is loaded.
    labels=load_labels(directory)
    labels['building_review']['approved']=True
    labels['templates'][0]['approved']=True
    write_json(directory/config.LABELS_NAME,labels)
    assert BuildingMatcher(directory).templates==[]


def test_reject_correction_never_activates_template(buildings):
    directory,_=buildings
    sheet=directory/'review.png'
    render_building_review(directory,sheet)
    approve_buildings(directory,{1:'reject'},sheet)
    assert [label for label,_,_ in BuildingMatcher(directory).templates]==['TownHall']
    truth=json.loads((directory/config.BUILDING_TRUTH_NAME).read_text())
    assert truth['fixtures'][0]['buildings'][0]['approved'] is False


def test_hud_matches_are_excluded(buildings):
    directory,image=buildings
    x,y,w,h=445,950,80,65
    save_png(directory/'AirDefense.png',image[y:y+h,x:x+w])
    labels=load_labels(directory)
    labels['templates']=labels['templates'][:1]
    labels['templates'][0]['sha256']=hashlib.sha256((directory/'AirDefense.png').read_bytes()).hexdigest()
    labels['templates'][0]['approved']=True
    labels['building_review']=dict(approved=True)
    labels['templates'][0]['approved_signature']=building_signature(labels['templates'][0])
    write_json(directory/config.LABELS_NAME,labels)
    matcher=BuildingMatcher(directory)
    assert len(matcher.templates)==1
    assert matcher.find(image,ScreenProfile((2400,1080)),(1200,500))==(None,[])


def test_exact_real_crop_outside_base_is_rejected(buildings):
    directory,image=buildings
    # Actual scenery above-left of the search diamond, without modifying a frame.
    x,y,w,h=500,130,46,58
    save_png(directory/'AirDefense.png',image[y:y+h,x:x+w])
    labels=load_labels(directory)
    record=labels['templates'][0]
    record.update(approved=True,threshold=.99,
                  sha256=hashlib.sha256((directory/'AirDefense.png').read_bytes()).hexdigest())
    labels['templates']=[record]
    record['approved_signature']=building_signature(record)
    write_json(directory/config.LABELS_NAME,labels)
    matcher=BuildingMatcher(directory)
    assert len(matcher.templates)==1
    _,found=matcher.find(image,ScreenProfile((2400,1080)),(1200,480))
    assert not any(abs(d.bbox.center[0]-(x+w//2))<10 and
                   abs(d.bbox.center[1]-(y+h//2))<10 for d in found)


@pytest.mark.parametrize('name',['base_007.png'])
def test_approved_ad_matches_generalize_to_non_template_fixtures(name):
    from vision.tools.audit_buildings import score_centers
    labels=load_labels(config.TEMPLATE_DIR)
    records=[r for r in labels['templates'] if r.get('origin')=='auto_buildings' and r.get('approved')]
    if not records:
        pytest.skip('Building templates await explicit user approval.')
    assert name not in {r['source'].split('/')[-1] for r in records}
    truth=json.loads((config.TEMPLATE_DIR/'buildings_holdout_provisional.json').read_text())
    fixture=next(f for f in truth['fixtures'] if f['source']==name)
    base=Vision().analyze_base(read_image(config.FIXTURE_DIR/'bases'/name))
    score=score_centers(base.defenses,[c['center'] for c in fixture['buildings']],config.BUILDING_EVAL_CENTER_TOLERANCE)
    # Current coverage is partial; these provisional annotations are not approval.
    assert score['tp']>=1
    assert score['fp']==0
    if base.town_hall:
        assert base.town_hall.label in {'TownHall9','TownHall10','TownHall11'}


def test_building_matching_additional_time_under_budget(buildings):
    directory,image=buildings
    approve_test_buildings(directory)
    matcher=BuildingMatcher(directory)
    profile=ScreenProfile((2400,1080))
    matcher.find(image,profile,(1200,480))
    elapsed=[]
    for _ in range(3):
        start=time.perf_counter()
        matcher.find(image,profile,(1200,480))
        elapsed.append(time.perf_counter()-start)
    assert statistics.median(elapsed)<.4


def test_all_production_ad_templates_stay_within_matching_budget():
    matcher=BuildingMatcher(config.TEMPLATE_DIR)
    if not matcher.templates:
        pytest.skip('Building templates await explicit user approval.')
    image=read_image(config.FIXTURE_DIR/'bases/base_001.png')
    profile=ScreenProfile((2400,1080))
    matcher.find(image,profile,(1200,480))
    samples=[]
    for _ in range(3):
        start=time.perf_counter()
        matcher.find(image,profile,(1200,480))
        samples.append(time.perf_counter()-start)
    assert statistics.median(samples)<.4


def test_grid_mapping_uses_real_pixel_dimensions():
    image=read_image(config.FIXTURE_DIR/'bases/base_001.png')[300:470,700:950]
    marked,cells=numbered_grid(image,100)
    assert marked.shape==image.shape
    assert cells[6]==(200,100,50,70)


def test_town_hall_preparation_preserves_prior_ad_approval(buildings,monkeypatch):
    directory,_=buildings
    approve_test_buildings(directory)
    labels=load_labels(directory)
    candidate=next(r for r in labels['templates'] if r['label']=='TownHall')
    original_ad=next(r for r in labels['templates'] if r['label']=='AirDefense').copy()
    original_review=labels['building_review'].copy()
    class FakeConfirmation:
        def read_json(self,image,prompt):
            return dict(crops=[dict(id=1,label='TownHall',level=9)])
    monkeypatch.setattr(config,'DEBUG_DIR',directory/'debug')
    prepare_candidates([dict(source='base_001.png',buildings=[candidate])],FakeConfirmation(),directory,['TownHall'],
                       review_path=directory/'debug/th.png')
    labels=load_labels(directory)
    assert next(r for r in labels['templates'] if r['label']=='AirDefense')['approved'] is True
    assert next(r for r in labels['templates'] if r['label']=='TownHall')['approved'] is False
    assert next(r for r in labels['templates'] if r['label']=='AirDefense')==original_ad
    assert labels['building_review']==original_review
    assert next(r for r in labels['templates'] if r['label']=='TownHall')['level_origin']=='llm_proposal'
    assert [label for label,_,_ in BuildingMatcher(directory).templates]==['AirDefense']


@pytest.mark.parametrize('town_first',[True,False])
def test_separate_reviews_keep_numbers_hashes_and_approval_scopes(buildings,town_first):
    directory,_=buildings
    # Simulate the already-issued AD sheet before introducing the TH candidate.
    labels=load_labels(directory)
    town=labels['templates'].pop()
    write_json(directory/config.LABELS_NAME,labels)
    ad_sheet=directory/'buildings_review.png'
    render_building_review(directory,ad_sheet)
    original=ad_sheet.read_bytes()
    preserve_building_review(directory)
    labels=load_labels(directory)
    labels['templates'].append(town)
    write_json(directory/config.LABELS_NAME,labels)
    th_sheet=directory/'buildings_review_th.png'
    render_building_review(directory,th_sheet,classes=['TownHall'])
    labels=load_labels(directory)
    assert [r['building_review_id'] for r in labels['templates']]==[1,2]
    assert ad_sheet.read_bytes()==original
    first,second=(th_sheet,ad_sheet) if town_first else (ad_sheet,th_sheet)
    approve_buildings(directory,review_path=first)
    labels=load_labels(directory)
    assert sum(r['approved'] for r in labels['templates'])==1
    approve_buildings(directory,review_path=second)
    assert all(r['approved'] for r in load_labels(directory)['templates'])
    assert all(c['approved'] for f in json.loads((directory/config.BUILDING_TRUTH_NAME).read_text())['fixtures']
               for c in f['buildings'])


@pytest.mark.parametrize('path',sorted((config.FIXTURE_DIR/'bases').glob('*.png')))
def test_production_approved_buildings_stay_out_of_hud(path):
    vision=Vision()
    if not vision.buildings.templates:
        pytest.skip('Building templates await explicit user approval.')
    base=vision.analyze_base(read_image(path))
    assert len(base.defenses)<=4
    found=base.defenses+([base.town_hall] if base.town_hall else [])
    # Reference masks mirrored from strategy HUD_MASK_REF, all original fixtures.
    for detection in found:
        b=detection.bbox
        for (left,top,right,bottom),_ in config.BUILDING_HUD_MASKS:
            assert not (b.x<right and b.x+b.w>left and b.y<bottom and b.y+b.h>top)


@pytest.mark.parametrize('path',sorted((config.FIXTURE_DIR/'bases_zoomed').glob('*.png')))
def test_production_approved_matcher_does_not_crash_on_zoomed_fixtures(path):
    vision=Vision()
    assert len(vision.buildings.templates)==approved_production_count()
    assert vision.analyze_base(read_image(path)).zoom_ok is False


def test_base_005_coverage_follows_approved_catalog():
    from vision.tools.audit_buildings import false_negative_candidates
    vision=Vision()
    image=read_image(config.FIXTURE_DIR/'bases/base_005.png')
    base=vision.analyze_base(image)
    truth=json.loads((config.TEMPLATE_DIR/'buildings_holdout_provisional.json').read_text())
    centers=[c['center'] for c in truth['fixtures'][0]['buildings']]
    failures=false_negative_candidates(vision.buildings,image,ScreenProfile((2400,1080)),base.defenses,centers)
    approved_sources={r['source'] for r in vision.buildings.records if r['label']=='AirDefense'}
    if 'tests/fixtures/bases/base_005.png' in approved_sources:
        assert base.defenses and len(failures)<len(centers)
    else:
        assert base.defenses==[] and len(failures)==4


def test_changed_approved_png_stays_inactive_after_render(tmp_path):
    for name in ('buildings','building_reviews'):
        shutil.copytree(config.TEMPLATE_DIR/name,tmp_path/name)
    for name in (config.LABELS_NAME,config.BUILDING_TRUTH_NAME):
        shutil.copy2(config.TEMPLATE_DIR/name,tmp_path/name)
    original_review=load_labels(tmp_path)['building_review']
    old_sheet=tmp_path/original_review['image']
    shutil.copy2(config.DEBUG_DIR/original_review['image'],old_sheet)
    count=approved_production_count()
    assert len(BuildingMatcher(tmp_path).templates)==count
    render_building_review(tmp_path,tmp_path/'unchanged.png',record_ids=list(range(1,13)))
    assert len(BuildingMatcher(tmp_path).templates)==count
    labels=load_labels(tmp_path)
    records=[r for r in labels['templates'] if r.get('origin')=='auto_buildings']
    first=next(r for r in records if r['building_review_id']==1)
    second=next(r for r in records if r['building_review_id']==2)
    (tmp_path/first['path']).write_bytes((tmp_path/second['path']).read_bytes())
    assert len(BuildingMatcher(tmp_path).templates)==count-1
    sheet=tmp_path/'changed.png'
    render_building_review(tmp_path,sheet,record_ids=[1])
    assert len(BuildingMatcher(tmp_path).templates)==count-1
    assert load_labels(tmp_path)['templates'][labels['templates'].index(first)]['approved'] is False
    with pytest.raises(ValueError,match='identity changed'):
        approve_buildings(tmp_path,review_path=old_sheet)
    assert len(BuildingMatcher(tmp_path).templates)==count-1
    approve_buildings(tmp_path,review_path=sheet)
    assert len(BuildingMatcher(tmp_path).templates)==count


@pytest.mark.parametrize('field,value',[('label','TownHall'),('level',8),('level_group','other'),
    ('roi',[951,396,46,58]),('source','tests/fixtures/bases/base_002.png')])
def test_changed_identity_cannot_reuse_approval(buildings,field,value):
    directory,_=buildings
    approve_test_buildings(directory)
    labels=load_labels(directory)
    labels['templates'][0][field]=value
    write_json(directory/config.LABELS_NAME,labels)
    assert len(BuildingMatcher(directory).templates)==1
    render_building_review(directory,directory/'updated.png')
    assert len(BuildingMatcher(directory).templates)==1
    with pytest.raises(ValueError,match='identity changed'):
        approve_buildings(directory,review_path=directory/'review.png')
    assert len(BuildingMatcher(directory).templates)==1
    approve_buildings(directory,review_path=directory/'updated.png')
    assert len(BuildingMatcher(directory).templates)==2


def test_overlapping_reviews_validate_their_own_manifest(buildings):
    directory,_=buildings
    first,second=directory/'first.png',directory/'second.png'
    # Allocate stable IDs, then issue two sheets which both contain the AD.
    render_building_review(directory,directory/'initial.png')
    render_building_review(directory,first,record_ids=[1])
    old=load_labels(directory)['building_reviews'][first.name].copy()
    labels=load_labels(directory)
    labels['templates'][0]['level']=8
    write_json(directory/config.LABELS_NAME,labels)
    render_building_review(directory,second,record_ids=[1,2])
    assert load_labels(directory)['building_reviews'][first.name]==old
    with pytest.raises(ValueError,match='identity changed'):
        approve_buildings(directory,review_path=first)
    assert BuildingMatcher(directory).templates==[]
    approve_buildings(directory,review_path=second)
    assert len(BuildingMatcher(directory).templates)==2
    with pytest.raises(ValueError,match='identity changed'):
        approve_buildings(directory,review_path=first)


def test_review_manifest_corruption_fails_closed(buildings):
    directory,_=buildings
    sheet=directory/'review.png'
    render_building_review(directory,sheet)
    review=load_labels(directory)['building_review']
    path=directory/review['manifest_file']
    path.write_bytes(path.read_bytes()+b' ')
    with pytest.raises(ValueError,match='manifest changed'):
        approve_buildings(directory,review_path=sheet)
    assert BuildingMatcher(directory).templates==[]


def test_production_user_approved_town_halls_emit_confirmed_levels():
    labels=load_labels(config.TEMPLATE_DIR)
    proposals=[r for r in labels['templates'] if r.get('label')=='TownHall']
    assert proposals and all(r.get('approved') is True for r in proposals)
    assert all(r.get('level_origin')=='user' for r in proposals)
    assert labels['building_reviews']['buildings_review_th.png']['approved'] is True
    vision=Vision()
    assert len(vision.buildings.templates)==approved_production_count()
    for record in proposals:
        name=record['source'].split('/')[-1]
        found=vision.analyze_base(read_image(config.FIXTURE_DIR/'bases'/name)).town_hall
        assert found is not None and found.label==f'TownHall{record["level"]}'


@pytest.mark.parametrize('name',['base_001.png','base_005.png','base_010.png'])
def test_parallel_building_matching_preserves_serial_output(name,monkeypatch):
    image=read_image(config.FIXTURE_DIR/'bases'/name)
    matcher=BuildingMatcher(config.TEMPLATE_DIR)
    profile=ScreenProfile(image.shape[1::-1])
    monkeypatch.setattr(config,'BUILDING_MATCH_WORKERS',1)
    serial=matcher.find(image,profile,(1200,480))
    monkeypatch.setattr(config,'BUILDING_MATCH_WORKERS',4)
    assert matcher.find(image,profile,(1200,480))==serial


def test_user_confirmed_level_is_signed_and_emitted(buildings):
    directory,image=buildings
    sheet=directory/'levels.png'
    render_building_review(directory,sheet)
    approve_buildings(directory,review_path=sheet,levels={2:10})
    base=Vision(directory).analyze_base(image)
    assert base.town_hall is not None and base.town_hall.label=='TownHall10'
    labels=load_labels(directory)
    labels['templates'][1]['level_origin']='llm_proposal'
    write_json(directory/config.LABELS_NAME,labels)
    assert [label for label,_,_ in BuildingMatcher(directory).templates]==['AirDefense']


def test_evaluation_approval_is_separate_and_rejects_changed_annotations(tmp_path):
    from vision.tools.review_labels import prepare_holdout_review,approve_holdout
    path=tmp_path/'buildings_holdout_provisional.json'
    shutil.copy2(config.TEMPLATE_DIR/path.name,path)
    prepare_holdout_review(tmp_path,config.DEBUG_DIR)
    approved=approve_holdout(tmp_path,config.DEBUG_DIR)
    assert approved['approved'] and all(f['user_approved'] for f in approved['fixtures'])
    assert not (tmp_path/config.LABELS_NAME).exists()
    approved['fixtures'][0]['buildings'][0]['center'][0]+=1
    write_json(path,approved)
    with pytest.raises(ValueError,match='annotations changed'):
        approve_holdout(tmp_path,config.DEBUG_DIR)


def test_town_hall_approval_does_not_change_air_defense_holdout(tmp_path,monkeypatch):
    from vision.tools import audit_buildings
    directory=tmp_path/'templates'
    shutil.copytree(config.TEMPLATE_DIR,directory)
    # Reconstruct the pre-activation state in this isolated copy so this
    # regression continues to exercise TH-only approval after production grows.
    labels=load_labels(directory)
    for record in labels['templates']:
        if record.get('origin')=='auto_buildings' and record.get('building_review_id',0)>=13:
            record['approved']=False
            record.pop('approved_signature',None)
            if record['label']=='TownHall':
                record['level_origin']='llm_proposal'
    write_json(directory/config.LABELS_NAME,labels)
    truth_path=directory/config.BUILDING_TRUTH_NAME
    truth=json.loads(truth_path.read_text())
    # Keep the three annotated holdouts and one incomplete TH-only control;
    # immutable review evidence and all actual template images remain intact.
    truth['fixtures']=[f for f in truth['fixtures'] if f['source'] in
                       {'base_005.png','base_006.png','base_007.png','base_010.png'}]
    write_json(truth_path,truth)
    # Exercise real building detection and approval; loot and benchmarking are
    # unrelated to class-specific provenance and would only slow this regression.
    monkeypatch.setattr(Vision,'_number',lambda *args:None)
    before=audit_buildings.audit(directory,include_timing=False,include_diagnostics=False)
    assert before['ad_template_sources']==[f'base_{i:03d}.png' for i in range(1,5)]
    assert before['holdout_fixture_sources']==['base_005.png','base_006.png','base_007.png']
    assert {key:before['holdout'][key] for key in ('tp','fp','fn')}==dict(tp=6,fp=0,fn=6)
    sheet=tmp_path/'buildings_review_th.png'
    shutil.copy2(config.DEBUG_DIR/sheet.name,sheet)
    approve_buildings(directory,review_path=sheet)  # Only this isolated copy.
    after=audit_buildings.audit(directory,include_timing=False,include_diagnostics=False)
    assert len(BuildingMatcher(directory).templates)==17
    assert after['ad_template_sources']==before['ad_template_sources']
    assert after['approved_ad_template_count']==before['approved_ad_template_count']==12
    assert after['holdout_fixture_sources']==before['holdout_fixture_sources']
    assert after['holdout']==before['holdout']
    # AD approval from base_006, unlike TH approval, really changes AD provenance.
    ad_sheet=tmp_path/'ad_base006.png'
    render_building_review(directory,ad_sheet,record_ids=[17,18])
    approve_buildings(directory,review_path=ad_sheet)
    ad_after=audit_buildings.audit(directory,include_timing=False,include_diagnostics=False)
    assert ad_after['approved_ad_template_count']==14
    assert 'base_006.png' in ad_after['ad_template_sources']
    assert ad_after['holdout_fixture_sources']==['base_005.png','base_007.png']


def test_t60_new_templates_strictly_non_holdout_and_signed():
    labels=load_labels(config.TEMPLATE_DIR)
    t60_records=[r for r in labels['templates']
                 if r.get('origin')=='auto_buildings' and r.get('building_review_id',0)>=24]
    assert len(t60_records)==13
    holdout_names={'base_005.png','base_006.png','base_007.png'}
    for record in t60_records:
        assert record['approved'] is True
        assert record['source'].split('/')[-1] not in holdout_names
        assert record['approved_signature']==building_signature(record)
        path=config.TEMPLATE_DIR/record['path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        crop=read_image(path)
        assert crop.shape[0]<=140 and crop.shape[1]<=140


def test_t60_strict_oos_and_full_holdout_recall_zero_fp():
    from vision.boundary import analyze_boundary
    from vision.tools.audit_buildings import score_centers
    provisional=json.loads((config.TEMPLATE_DIR/'buildings_holdout_provisional.json').read_text())
    holdout_names={'base_005.png','base_006.png','base_007.png'}
    expected_th={'base_005.png':(1192,492),'base_006.png':(1165,475),'base_007.png':(1197,498)}

    full_matcher=BuildingMatcher(config.TEMPLATE_DIR)
    oos_matcher=BuildingMatcher(config.TEMPLATE_DIR)
    oos_pairs=[(t,r) for t,r in zip(oos_matcher.templates,oos_matcher.records)
               if r['source'].split('/')[-1] not in holdout_names]
    oos_matcher.templates=[t for t,_ in oos_pairs]
    oos_matcher.records=[r for _,r in oos_pairs]
    oos_matcher._scaled_cache.clear()

    oos_tp=oos_fp=oos_fn=0
    full_tp=full_fp=full_fn=0
    for fixture in provisional['fixtures']:
        name=fixture['source']
        image=read_image(config.FIXTURE_DIR/'bases'/name)
        profile=ScreenProfile(image.shape[1::-1])
        _,_,_,center=analyze_boundary(image,profile)
        centers=[b['center'] for b in fixture['buildings'] if b['label']=='AirDefense']

        th_oos,ads_oos=oos_matcher.find(image,profile,center)
        sc_oos=score_centers(ads_oos,centers,config.BUILDING_EVAL_CENTER_TOLERANCE)
        oos_tp+=sc_oos['tp']; oos_fp+=sc_oos['fp']; oos_fn+=sc_oos['fn']
        assert th_oos is not None and th_oos.label=='TownHall10'
        tx,ty=expected_th[name]
        assert (th_oos.bbox.center[0]-tx)**2+(th_oos.bbox.center[1]-ty)**2<=35**2

        th_full,ads_full=full_matcher.find(image,profile,center)
        sc_full=score_centers(ads_full,centers,config.BUILDING_EVAL_CENTER_TOLERANCE)
        full_tp+=sc_full['tp']; full_fp+=sc_full['fp']; full_fn+=sc_full['fn']
        assert th_full is not None and th_full.label=='TownHall10'

    assert oos_fp==0 and oos_tp>=11 and oos_tp/(oos_tp+oos_fn)>=0.90
    assert (full_tp,full_fp,full_fn)==(12,0,0)
