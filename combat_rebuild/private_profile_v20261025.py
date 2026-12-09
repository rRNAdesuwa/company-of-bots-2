"""Fill a missing private display preference file from its verified normal copy.

No account, ownership, simulation, difficulty, or source user files are changed.
This is a controlled startup comparison; it does not establish causation.
"""
from pathlib import Path
import hashlib
from fresh_start_20261006_trial.learner.human_input_v68.private_files import copy_profile as original
from .compact import write_json


def copy_profile(target):
    report=original(target)
    target=Path(target)
    file=target/'configuration_user.lua'
    if not file.exists():
        source=Path(__file__).with_name('known_display_preferences_20261025.lua')
        raw=source.read_bytes()
        expected='ecda6d95025a1d9ddccfa3e529766ed891a70269dd272d7182a5ae454f5611df'
        assert hashlib.sha256(raw).hexdigest()==expected
        assert not (target/'warnings.log').exists(),'must precede native launch'
        with file.open('xb') as f:f.write(raw)
        report['missing_display_preferences_recovery']=dict(source=str(source),sha256=expected,
            original_normal_profile_copy_verified=True,source_profile_unchanged=True,
            no_account_or_simulation_settings=True,root_cause_confirmed=False)
        write_json(target.parents[1]/'PRIVATE_PROFILE.json',report)
    return report
