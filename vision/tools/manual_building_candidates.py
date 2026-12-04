"""Prepare the six visually audited AD misses for explicit user review; no API."""

import hashlib
import json

from vision import config
from vision.tools.auto_army import save_png
from vision.tools.crop_templates import read_image
from vision.tools.llm_vision import write_json
from vision.tools.review_labels import load_labels,render_building_review


# Manual crops of original screenshots; not level assertions or approved truth.
CROPS=(('base_005.png',(1171,273,56,70)),
       ('base_005.png',(922,461,54,70)),
       ('base_005.png',(1423,457,54,70)),
       ('base_005.png',(1169,642,58,74)),
       ('base_006.png',(1170,297,58,70)),
       ('base_006.png',(1130,605,56,70)))


def main():
    labels=load_labels(config.TEMPLATE_DIR)
    truth=json.loads((config.TEMPLATE_DIR/config.BUILDING_TRUTH_NAME).read_text())
    if any(r.get('annotation_origin')=='manual_fn_review' for r in labels['templates']):
        raise ValueError('Manual FN review already exists; do not overwrite a pending review.')
    next_id=max(r.get('building_review_id',0) for r in labels['templates'])+1
    ids=[]
    for offset,(source,roi) in enumerate(CROPS):
        image=read_image(config.FIXTURE_DIR/'bases'/source)
        x,y,w,h=roi
        idx=next_id+offset
        path=f'buildings/building_{idx:03d}_AirDefense_manual.png'
        save_png(config.TEMPLATE_DIR/path,image[y:y+h,x:x+w])
        record=dict(name=f'building_{idx:03d}_AirDefense_manual',label='AirDefense',category='defense',
                    level=None,level_group=None,roi=list(roi),center=[x+w//2,y+h//2],
                    source=f'tests/fixtures/bases/{source}',source_size=list(image.shape[1::-1]),
                    path=path,origin='auto_buildings',annotation_origin='manual_fn_review',
                    approved=False,building_review_id=idx,threshold=config.BUILDING_MATCH_THRESHOLD,
                    sha256=hashlib.sha256((config.TEMPLATE_DIR/path).read_bytes()).hexdigest())
        labels['templates'].append(record)
        fixture=next((f for f in truth['fixtures'] if f['source']==source),None)
        if fixture is None:
            fixture=dict(source=source,complete=False,user_approved=False,buildings=[])
            truth['fixtures'].append(fixture)
        fixture['buildings'].append(dict(record))
        ids.append(idx)
    truth['approved']=False
    write_json(config.TEMPLATE_DIR/config.LABELS_NAME,labels)
    write_json(config.TEMPLATE_DIR/config.BUILDING_TRUTH_NAME,truth)
    render_building_review(config.TEMPLATE_DIR,config.DEBUG_DIR/'buildings_review_ad2.png',record_ids=ids)
    print(f'Pending manual AD review: {ids}; existing approvals unchanged.')


if __name__=='__main__':
    main()
