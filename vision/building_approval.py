"""Bind explicit approval to building bytes and the reviewed identity."""

import hashlib
import json
from pathlib import Path


def building_signature(record):
    fields=('sha256','path','label','category','level','level_group','roi','source',
            'source_size','threshold','origin','members')
    identity={key:record.get(key) for key in fields}
    # Legacy proposals/AD signatures stay valid; explicit level confirmation
    # becomes signed identity before runtime may emit a numeric TH label.
    if record.get('level_origin')=='user':
        identity['level_origin']='user'
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def immutable_file(directory, prefix, data):
    digest=hashlib.sha256(data).hexdigest()
    relative=f'building_reviews/{prefix}_{digest}.json'
    path=Path(directory)/relative
    path.parent.mkdir(parents=True,exist_ok=True)
    try:
        with path.open('xb') as output:
            output.write(data)
    except FileExistsError:
        if path.read_bytes()!=data:
            raise ValueError('Immutable building review evidence changed.')
    return relative,digest


def bind_review_manifest(directory, review, records):
    """Called only on render or explicit verified legacy migration, never approve."""
    truth=(Path(directory)/review['truth_file']).read_bytes()
    if hashlib.sha256(truth).hexdigest()!=review['truth_sha256']:
        raise ValueError('Building truth changed after review.')
    review['truth_file'],_=immutable_file(directory,'truth',truth)
    signatures={str(r['building_review_id']):building_signature(r) for r in records}
    if len(signatures)!=len(records) or set(map(int,signatures))!=set(review['record_ids']):
        raise ValueError('Duplicate or missing building review IDs.')
    manifest=dict(version=1,image=review['image'],image_sha256=review['sha256'],
                  truth_sha256=review['truth_sha256'],signatures=signatures)
    data=(json.dumps(manifest,sort_keys=True,indent=2)+'\n').encode()
    review['manifest_file'],review['manifest_sha256']=immutable_file(directory,'manifest',data)


def read_review_manifest(directory, review):
    relative=review.get('manifest_file')
    if not relative:
        raise ValueError('Building review has no immutable manifest; verified migration or new review required.')
    root=Path(directory).resolve()
    path=(root/relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError('Building review manifest outside template directory.')
    data=path.read_bytes()
    if hashlib.sha256(data).hexdigest()!=review.get('manifest_sha256'):
        raise ValueError('Building review manifest changed.')
    manifest=json.loads(data)
    if (manifest.get('image')!=review['image'] or manifest.get('image_sha256')!=review['sha256']
        or manifest.get('truth_sha256')!=review['truth_sha256']
        or set(manifest.get('signatures',{}))!={str(i) for i in review['record_ids']}):
        raise ValueError('Building review manifest does not match selected review.')
    return manifest
