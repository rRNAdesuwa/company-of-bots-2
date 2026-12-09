"""Original UI ledger/observation closure, independent of subject existence."""
from pathlib import Path
import hashlib,json


def validate_UI_cleanup(cleanup,observations,output,*,raise_error=True):
    try:
        path=Path(output).resolve()/'NORMAL_UI_READBACK_V42.jsonl'
        assert observations>0 and cleanup['issued_steps']==observations
        assert cleanup['plan_steps']==161 and cleanup['original_owned_only'] is True
        assert cleanup['mouse_buttons_sent']==cleanup['simulation_commands_sent']==0
        assert Path(cleanup['path']).resolve()==path
        assert hashlib.sha256(path.read_bytes()).hexdigest()==cleanup['sha256']
        for index,line in enumerate(path.open('rb')):
            row=json.loads(line);assert row['index']==index
            assert row['subject_or_tooltip_existence_inferred'] is False
            assert row['mouse_buttons_sent']==row['simulation_commands_sent']==0
            assert row['render_not_before_unix_ns']-row['issued_at_unix_ns']>=row['minimum_dwell_ns']>=550000000
        assert index+1==observations
        return True
    except (AssertionError,KeyError,OSError,ValueError):
        if raise_error:raise
        return False
