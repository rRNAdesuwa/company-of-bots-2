"""Original owned OCR helper return is part of formal observation admission."""
from pathlib import Path
from .player_visible_text_v41 import WORKER,POWERSHELL,sha


def validate_text_cleanup(cleanup,observations):
    assert type(observations) is int and observations>0
    assert cleanup['normal_close'] is True and cleanup['returncode']==0
    assert cleanup['original_worker_return_retained'] is True
    assert cleanup['requests']==observations
    identity=cleanup['identity']
    assert Path(identity['executable']).resolve()==POWERSHELL.resolve()
    assert sha(identity['executable'])==identity['executable_sha256']
    assert Path(identity['worker']).resolve()==WORKER.resolve() and sha(WORKER)==identity['worker_sha256']
    assert identity['argv'][1:]==['-NoProfile','-NonInteractive','-ExecutionPolicy','Bypass',
        '-File',str(WORKER),'-LanguageTag','en-US']
    assert type(identity['pid']) is int and identity['pid']>0 and identity['create_time']>0
    files=cleanup['runtime_files'];assert files and any('windows.media.ocr' in p.lower() for p in files)
    assert all(sha(p)==wanted for p,wanted in files.items())
    return True
