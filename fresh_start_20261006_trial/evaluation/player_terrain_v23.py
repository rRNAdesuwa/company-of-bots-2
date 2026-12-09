"""Authored initial terrain and public boundaries, never live hidden terrain."""
from pathlib import Path
import hashlib
import json
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
BINDING=ROOT/'audit/player_view_20261011/PUBLIC_TERRAIN_BINDING_1791656659605356600.json'
BINDING_SHA='50e012bc1acfe51b5804129c5816c04f55ebd3e283696fd1df09e5f282db6261'
ASSET_SHA='8aeb017d4c3a894e69703717a8c2bddd0237562b60427ee7c1c77bfc3bd5dfcb'
_cache=None


def load():
    global _cache
    if _cache is not None:return _cache
    raw=BINDING.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=BINDING_SHA:raise ValueError('terrain native proof changed')
    manifest=json.loads(raw);asset=Path(manifest['asset'])
    if manifest['map']!='4p_across_the_rhine' or manifest['live_dynamic_state_available'] is not False:
        raise ValueError('terrain knowledge scope')
    if hashlib.sha256(asset.read_bytes()).hexdigest()!=ASSET_SHA:raise ValueError('terrain authored asset changed')
    with np.load(asset,allow_pickle=False) as archive:
        height=archive['height'].copy();regions=archive['region_anchor'].copy()
    if height.shape!=(449,513) or regions.shape!=(224,256,4) or not np.isfinite(height).all() or not np.isfinite(regions).all():
        raise ValueError('terrain grid shape/finiteness')
    # Twenty original heights per token plus explicit mesh coordinates/shape.
    # Power-of-two scaling preserves the original float32 samples exactly.
    flat=height.reshape(-1);n=(len(flat)+19)//20
    hf=np.zeros((n,24),np.float32);values=np.zeros(n*20,np.float32);values[:len(flat)]=flat/128
    hf[:,:20]=values.reshape(n,20);start=np.arange(n)*20
    hf[:,20]=((start%513)-256)/256;hf[:,21]=((start//513)-224)/256
    hf[:,22]=513/1024;hf[:,23]=449/1024
    # Four region cells per token. Each cell keeps its world centre and the
    # associated public point's coordinates/kind, not opaque native sector IDs.
    z,x=np.indices((224,256));cell=np.zeros((224,256,6),np.float32)
    cell[:,:,0]=(x*2+1-256)/256;cell[:,:,1]=(z*2+1-224)/256
    cell[:,:,2:4]=regions[:,:,:2]/256;cell[:,:,4]=regions[:,:,2]/4;cell[:,:,5]=regions[:,:,3]
    rf=cell.reshape(-1,24).copy()
    encoded={}
    for name,features,bucket,count in (
        ('public_height_static',hf,64001,height.size),
        ('public_regions_static',rf,64002,224*256)):
        features.flags.writeable=False
        bp=np.full(len(features),bucket,np.int64);bp.flags.writeable=False
        data=dict(features=features,blueprints=bp)
        receipt=dict(admitted_source_samples=count,encoded_source_samples=count,dropped_source_samples=0,
            encoded_leaf_count=count,admitted_leaf_count=count,dropped_leaf_count=0,neural_token_count=len(features),
            semantic_sha256=ASSET_SHA,knowledge='authored_initial_public_map',current_dynamic_truth=False,
            neural_bytes_sha256=hashlib.sha256(features.tobytes()+bp.tobytes()).hexdigest())
        encoded[name]=(data,receipt)
    identity=dict(schema='authored_public_terrain_v23',map='4p_across_the_rhine',
        initial_geometry_only=True,current_dynamic_state_available=False,
        extent=[-256,256,-224,224],height_shape=[449,513],region_shape=[224,256])
    _cache=identity,encoded
    return _cache
