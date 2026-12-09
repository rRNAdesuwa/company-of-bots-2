"""Typed facts for an already admitted player observation; no visibility guess.

Strings have a length token and every UTF-8 byte in sequence. In particular,
displayed text is not replaced by a whole-string category hash. Paths carry
field identity and list positions; binding IDs remain excluded by the projector.
"""
from __future__ import annotations
import hashlib
import numpy as np
from .player_view_features_v23 import feature, leaves

SCHEMA='player_render_typed_UTF8_facts_v61'

def compile_admitted(value, domain):
    if not isinstance(domain,str) or not domain:
        raise ValueError('missing admitted domain identity')
    rows=[];categories=[];strings=bytes_count=leaf_count=0
    def append(path,value,*,byte=None,index=None,length=None):
        f,bp=feature(path,value)
        if byte is not None:
            # Raw byte and index are independently recoverable from the actual
            # float32 array. A resource guard rejects, never cuts off a string.
            if index>=2**24 or length>=2**24:
                raise ValueError('UTF8 position cannot be represented exactly')
            f[0]=byte/255.;f[1]=index/1024.;f[6]=length/1024.;f[7]=1
        rows.append(f);categories.append(bp)
    for path,item in leaves(value,(domain,)):
        leaf_count+=1
        if isinstance(item,str):
            encoded=item.encode('utf8',errors='strict');strings+=1;bytes_count+=len(encoded)
            append((*path,'UTF8_length'),len(encoded))
            for i,b in enumerate(encoded):
                append((*path,'UTF8_byte'),b,byte=b,index=i,length=len(encoded))
        else:append(path,item)
    features=np.stack(rows) if rows else np.empty((0,24),np.float32)
    blueprints=np.asarray(categories,np.int64)
    return dict(features=features,blueprints=blueprints),dict(schema=SCHEMA,
        original_leaves=leaf_count,strings=strings,UTF8_bytes=bytes_count,
        encoded_tokens=len(rows),dropped_leaves=0,dropped_UTF8_bytes=0,
        no_whole_string_hash_substitution=True,
        neural_bytes_sha256=hashlib.sha256(features.tobytes()+blueprints.tobytes()).hexdigest(),
        caller_must_supply_only_admitted_player_information=True)
