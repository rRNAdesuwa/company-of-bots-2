"""Static UI descriptions for references already admitted to the player view."""
from functools import lru_cache
from pathlib import Path
import copy
import hashlib
import json
import re
import time

CATALOG=Path(__file__).resolve().parents[2]/'audit/player_view_20261011/PUBLIC_UI_DISPLAY_TEMPLATES.json'
CATALOG_SHA='179495339241ea66ee7f706a79afdcd513ca9305d5deceb588781fb076ba5ed1'


def read_owned_native_locale(pid,create_time,output):
    import psutil
    output=Path(output).resolve();process=psutil.Process(pid)
    if output.parent.name!='diagnostics' or not output.name.startswith('player_view_v23_'):
        raise ValueError('locale evidence requires owned private output')
    if process.create_time()!=create_time or not Path(process.exe()).resolve().is_relative_to(output/'physical_instance'):
        raise ValueError('locale native identity mismatch')
    source=output/'physical_instance/user/warnings.log'
    with source.open('rb') as stream:prefix=stream.read(32768)
    markers=re.findall(rb"GAME -- (?:steam|platform) returned language '([^']+)'",prefix)
    if markers!=[b'english',b'english']:raise ValueError('native display language not audited')
    end=prefix.index(b"GAME -- platform returned language 'english'")
    end=prefix.index(b'\n',end)+1;prefix=prefix[:end]
    return dict(schema='owned_native_display_locale_v23',pid=pid,create_time=create_time,
        language='english',verified_at=time.time(),warnings=str(source),warnings_prefix_bytes=end,
        warnings_prefix_sha256=hashlib.sha256(prefix).hexdigest())


def verify_retained_locale(evidence):
    if evidence is None:return None
    if evidence.get('schema')!='owned_native_display_locale_v23' or evidence.get('language')!='english':
        raise ValueError('display locale evidence schema')
    with Path(evidence['warnings']).open('rb') as stream:prefix=stream.read(evidence['warnings_prefix_bytes'])
    if hashlib.sha256(prefix).hexdigest()!=evidence['warnings_prefix_sha256']:
        raise ValueError('native locale prefix changed')
    if re.findall(rb"GAME -- (?:steam|platform) returned language '([^']+)'",prefix)!=[b'english',b'english']:
        raise ValueError('native locale marker mismatch')
    return 'english'


@lru_cache(maxsize=1)
def catalog():
    raw=CATALOG.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=CATALOG_SHA:raise ValueError('public display catalog changed')
    result=json.loads(raw)
    if result['schema']!='public_static_ui_display_templates_v23':raise ValueError('display catalog schema')
    return result


def descriptions(admitted_view,*,language):
    # This helper only receives the projected player view, never a raw state.
    # A different runtime locale is unknown until its own catalog is audited.
    if language is None:return []
    if language!='english':raise ValueError('runtime display locale not audited')
    data=catalog();references=set()
    def visit(value):
        if isinstance(value,dict):
            for item in value.values():visit(item)
        elif isinstance(value,list):
            for item in value:visit(item)
        elif isinstance(value,str):
            symbol=value.replace('\\','/').lower()
            path=symbol if symbol.endswith('.rgd') else symbol+'.rgd'
            if path in data['blueprints']:references.add(path)
            elif '/' not in symbol:
                bp=data['unambiguous_short_names'].get(Path(symbol).stem)
                if bp:references.add(bp)
    for domain in ('initial_scenery','own_ui_status','visible_ui_status','own_squads','own_production',
                   'own_technology','own_commander','current_entities','minimap_markers','last_seen'):
        visit(admitted_view.get(domain,[]))
    result=[]
    for bp in sorted(references):
        fields=[]
        for item in data['blueprints'][bp]['display_templates']:
            allowed={k:copy.deepcopy(item[k]) for k in ('field','localized_template','localization_resolved','display_symbol') if k in item}
            # Neither localization IDs, source hashes nor opaque binding paths
            # are neural features. Unresolved templates remain explicitly unknown.
            if allowed not in fields:fields.append(allowed)
        result.append(dict(blueprint=bp,knowledge='public_static_UI_template',language=language,display=fields))
    return result
