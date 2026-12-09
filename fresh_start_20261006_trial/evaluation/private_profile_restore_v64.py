"""Restore the already retained Soviet preference in a NEW E diagnostic only."""
from pathlib import Path
import hashlib
import os
import shutil
import stat

W=Path(__file__).resolve().parents[2]
RETAINED=Path('F:/Programs/Promoter_Game_training/coh2training/fresh_start_20261006_trial/instances/lane_00/user/local.ini')
REAL=Path.home()/'Documents/My Games/Company of Heroes 2/local.ini'
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require_soviet(raw):
    values=[line.strip().split('=',1)[1].strip() for line in raw.decode('utf-8-sig').splitlines()
        if line.strip().startswith('latest_race=')]
    if values!=['soviet']:raise ValueError('unique retained Soviet local preference required')
def restore(target,*,expected_source_sha):
    target=Path(target).absolute()
    assert target.is_relative_to(W/'audit/player_view_20261011/provider_span_runtime_v64')
    assert target.drive.casefold()=='e:' and target.name=='user'
    for item in (target,*target.parents):
        if item.exists():assert not os.lstat(item).st_file_attributes & stat.FILE_ATTRIBUTE_REPARSE_POINT
    raw=RETAINED.read_bytes();assert hashlib.sha256(raw).hexdigest()==expected_source_sha
    require_soviet(raw);real_before=sha(REAL);destination=target/'local.ini'
    before=sha(destination) if destination.exists() else None
    assert not destination.exists() or not destination.samefile(RETAINED)
    shutil.copy2(RETAINED,destination)
    assert sha(destination)==sha(RETAINED)==expected_source_sha
    assert sha(REAL)==real_before
    return dict(source=str(RETAINED),source_sha256=expected_source_sha,destination=str(destination),
        previous_private_sha256=before,private_sha256=sha(destination),latest_race='soviet',
        real_user_ini_sha256=real_before,real_user_ini_unchanged=True,F_write=False,
        account_switch=False,roster_gate_still_required=True)
