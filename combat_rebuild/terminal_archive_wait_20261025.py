"""Wait for the owned game's late replay flush without another terminal poll."""
from pathlib import Path


def install(bound):
    adapter=bound['adapter'];original=adapter._archive_latest_replay_after
    output=Path(bound['output']).resolve()
    source=Path(adapter.configuration.replay_root).resolve()
    if source != output/'physical_instance/user/playback':
        raise ValueError('terminal replay wait requires this private game playback root')
    def archive(started_at,destination,**kwargs):
        if Path(destination).resolve()!=output/'episode_0001/terminal.rec':
            raise ValueError('terminal replay destination differs from owned episode')
        # Same freshness, nonempty, stable-size/mtime and atomic copy checks.
        # The game's actual terminal is still independently verified by runtime.
        kwargs['timeout']=60.0
        kwargs['diagnostics_path']=output/'episode_0001/terminal_archive_diagnostics.json'
        return original(started_at,destination,**kwargs)
    adapter._archive_latest_replay_after=archive
