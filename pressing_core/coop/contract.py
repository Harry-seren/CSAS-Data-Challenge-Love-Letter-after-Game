"""Shared definitions and the boundary between pre-press and later measurements."""
import json
from pathlib import Path

DEFS = json.loads((Path(__file__).parent / "definitions.json").read_text())
ACTIONS = ["hold", "cover", "double"]

# measured at time 0, before the second defender acts: allowed as adjustment features
LABEL_BEFORE = ["second_d0", "second_v0", "second_lane0", "second_goalside0", "escape0"]
# measured at time 0 + lag: the action itself and what it did to the carrier's space
LABEL_AFTER = ["second_d1", "second_lane1", "lanes_cut", "escape1", "escape1_without"]
LABEL = ["second", "action"] + LABEL_BEFORE + LABEL_AFTER



def key(t):
    return f"{t:.1f}"
