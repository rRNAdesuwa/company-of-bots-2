"""Omit only top-level research build/audit trees from new private games."""
from pathlib import Path
import hashlib
import os

MODULE_SHA='22834bb906aa875ec3276fa9cd6f25fccfac0c3a78ad50538868c418d5f1d093'

def runtime_files(source):
    source=Path(source).resolve();module=source/'RelicCoH2.module'
    raw=module.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=MODULE_SHA:raise ValueError('runtime module changed; staging exclusions require review')
    for line in raw.decode('utf-8-sig').splitlines():
        if line.strip().startswith(';') or '=' not in line:continue
        key,value=map(str.strip,line.split('=',1))
        if 'folder' in key.lower() or key.lower().startswith('archive.') or 'cache' in key.lower():
            if value.lower().replace('\\','/').split('/')[0] in ('build','audit'):
                raise ValueError('excluded research directory is now a runtime reference')
    for root,dirs,files in os.walk(source):
        if Path(root)==source:dirs[:]=[d for d in dirs if d.casefold() not in ('audit','build')]
        for name in files:yield Path(root)/name
