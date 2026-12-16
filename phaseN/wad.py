"""Import the released planner/simulator (wind-aware-delivery, MIT licence, cited as software) at a fixed commit.

The code is never copied into this repository. It is exported once with
    git -C <wind-aware-delivery> archive <commit> | tar -x -C ~/.cache/vlmB/wad_<commit>
(on Vast: the same archive, shipped with the job), and put on sys.path here. Every run checks that sim/VERSION
holds the expected commit, so results can never come from an untagged or edited copy.
"""
import os
import sys

# step slot A: wind-aware-delivery tag v3.0
COMMIT = os.environ.get("VLMB_WAD_COMMIT", "9356703d0a5c978d1bae8799ab043116713ad2f4")
ROOT = os.environ.get("VLMB_WAD_DIR", os.path.expanduser(f"~/.cache/vlmB/wad_{COMMIT[:7]}"))
SIM = os.path.join(ROOT, "sim")


def load():
    ver = open(os.path.join(SIM, "VERSION")).read().strip()
    if ver != COMMIT:
        raise RuntimeError(f"{SIM}: VERSION {ver} != expected {COMMIT}")
    if SIM not in sys.path:
        sys.path.insert(0, SIM)
    return ver


def gate_config(name):
    """The release's own v3.0 campaign config for this city (configs/gate/gate_<city>.yaml)."""
    return os.path.join(ROOT, "configs", "gate", f"gate_{name}.yaml")


def city_raster(name):
    """Path of a real city's raster in the release (byte-identical to this folder's data/cities)."""
    return os.path.join(ROOT, "data", "cities", f"{name}.npz")
