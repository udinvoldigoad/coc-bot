"""Bind existing T12 reviews to verified historical identities; never approve."""

import hashlib
import json
import subprocess

from vision import config
from vision.building_approval import building_signature,bind_review_manifest
from vision.tools.review_labels import load_labels
from vision.tools.llm_vision import write_json


def historical_labels(commit):
    return json.loads(subprocess.check_output(['git','show',f'{commit}:vision/templates/labels.json']))


def main():
    labels=load_labels(config.TEMPLATE_DIR)
    original=historical_labels('a668ded')  # User-approved AD #1-12, before signature changes.
    pending=historical_labels('54ae2f5')  # Issued AD #13-18 sheet, still unapproved.
    batches=[(labels['building_review'],original['building_review'],original,True),
             (labels['building_reviews']['buildings_review_ad2.png'],
              pending['building_reviews']['buildings_review_ad2.png'],pending,False)]
    verified=[]
    for review,evidence,old_labels,approved in batches:
        for key in ('image','sha256','truth_sha256','record_ids'):
            if review[key]!=evidence[key]:
                raise ValueError('Legacy review no longer matches verified history.')
        if review['approved'] is not approved:
            raise ValueError('Unexpected legacy review approval state.')
        image=config.DEBUG_DIR/review['image']
        truth=config.TEMPLATE_DIR/review['truth_file']
        if (hashlib.sha256(image.read_bytes()).hexdigest()!=evidence['sha256'] or
            hashlib.sha256(truth.read_bytes()).hexdigest()!=evidence['truth_sha256']):
            raise ValueError('Legacy image or truth no longer matches verified history.')
        records=[]
        for idx in review['record_ids']:
            current=[r for r in labels['templates'] if r.get('building_review_id')==idx]
            old=[r for r in old_labels['templates'] if r.get('building_review_id')==idx]
            if len(current)!=1 or len(old)!=1:
                raise ValueError('Missing or duplicate legacy review ID.')
            record,baseline=current[0],old[0]
            signature=building_signature(baseline)
            if (building_signature(record)!=signature or record['approved'] is not approved or
                hashlib.sha256((config.TEMPLATE_DIR/record['path']).read_bytes()).hexdigest()!=baseline['sha256']):
                raise ValueError('Legacy template changed; cannot migrate its approval evidence.')
            if approved and record.get('approved_signature')!=signature:
                raise ValueError('Legacy approval signature changed.')
            if not approved and record.get('approved_signature'):
                raise ValueError('Pending candidate has unexpected approval evidence.')
            records.append(record)
        verified.append((review,records))
    for review,records in verified:
        bind_review_manifest(config.TEMPLATE_DIR,review,records)
        for record in records:
            record.pop('reviewed_signature',None)
    write_json(config.TEMPLATE_DIR/config.LABELS_NAME,labels)
    print('Migrated immutable manifests: approved AD 1-12 unchanged; AD 13-18 remain pending.')


if __name__=='__main__':
    main()
