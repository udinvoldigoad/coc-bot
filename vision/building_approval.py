"""Bind explicit approval to building bytes and the reviewed identity."""

import hashlib
import json


def building_signature(record):
    fields=('sha256','path','label','category','level','level_group','roi','source',
            'source_size','threshold','origin','members')
    identity={key:record.get(key) for key in fields}
    return hashlib.sha256(json.dumps(identity,sort_keys=True,separators=(',',':')).encode()).hexdigest()
