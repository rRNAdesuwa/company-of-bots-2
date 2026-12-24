"""Offline contracts for the relocatable package. No process launch or account reads."""
import json
from pathlib import Path
from unittest.mock import patch

import pytest
import realtime_demo as demo
from policy import ACTIONS, BUILD, HOSTS, N, sha, weights
from promoter_coh2.settings import COMMANDERS, LABELS, ROSTER
import safety


def test_roster_and_labels():
    assert demo.LABELS is LABELS
    assert len(ACTIONS) == 24 and tuple(LABELS) == ACTIONS
    assert N == 102377
    assert list(demo.ro.OLD) == [r["id"] for r in ROSTER["maps"]]
    assert len(COMMANDERS["abilities"]) == 10
    for host in HOSTS:
        for row in ROSTER["maps"]:
            args = demo.parse_args(["--dry-run", "--map", row["scenario"], "--faction", host])
            roster, request = demo.make_request(args)
            assert roster["map_id"] == row["id"]
            assert request.runtime.speed == 1 and roster["slots"][1]["difficulty"] == 3


def test_invalid_side_and_digest():
    path = BUILD / "offline/soviet.bin"
    with pytest.raises(ValueError):
        weights(path, "german", sha(path))
    with pytest.raises(ValueError):
        weights(path, "soviet", "0" * 64)


def test_cli_dry_run_never_enters_launch_or_inventory():
    model = BUILD / "offline/german.bin"
    args = demo.parse_args(["--dry-run", "--model", str(model), "--no-duplex", "--no-sound", "--no-save-replay"])
    with patch.object(demo, "play", side_effect=AssertionError), \
         patch.object(demo, "stage_game", side_effect=AssertionError), \
         patch.object(safety, "personal", side_effect=AssertionError), \
         patch.object(demo.rt, "desktop_mode", return_value=(1920, 1080, 60)):
        report = demo.run(args)
    assert not report["launch"] and not report["display_compatible"]
    assert report["scar_mode"] == "syntax_only"
    assert report["model"]["sha256"] == sha(model)


def test_demo_denies_running_game():
    with patch.object(demo, "require_idle", side_effect=RuntimeError("busy")), \
         patch.object(demo, "stage_game", side_effect=AssertionError):
        with pytest.raises(RuntimeError, match="busy"):
            demo.run(demo.parse_args([]))


def test_private_config_is_readable():
    from catalog import ROWS
    from mines import SPEC
    from build import sources
    assert set(ROWS) == {f"{race}{i}" for race in "SG" for i in range(1, 6)}
    assert SPEC["tm35"][2] == 30
    assert any(name.endswith("cm_pair_vp.scar") for name in sources("B"))
    for item in (demo.GYM / "config").glob("*.json"):
        assert json.loads(item.read_text("utf8"))
