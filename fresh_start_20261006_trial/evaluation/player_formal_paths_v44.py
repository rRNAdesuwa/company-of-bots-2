"""Dedicated retained player observations, separate from all existing archives."""
from pathlib import Path

# E: has 43 GiB free; the first closed eight games retained 38 GiB. D: has
# 816 GiB free. No existing data are moved, deleted, or adopted for training.
FORMAL = Path('D:/COH2_Player_View_Archives/fresh_start_20261006_trial/formal_v44')
ARCHIVE_POOL = Path('D:/COH2_Player_View_Archives/fresh_start_20261006_trial/immutable_sga_v41')
