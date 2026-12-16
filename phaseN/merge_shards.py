"""Merge Phase N flight shards into one CSV per (city, split).

    python -m phaseN.merge_shards FLEET_DIR [--out out/phaseN]

Reads every FLEET_DIR/*/res/*.part.jsonl (one JSON list of rows per finished mission; the part files are complete even
when a shard's final CSV was never written). Each mission must appear exactly once per split with the flight seed of
missions.split; a split with a missing or unexpected mission is an error. A mission found twice (a shard rerun) is kept
once only if both copies are identical. Writes OUT/<city>_<split>.csv and OUT/manifest.json (counts, errors, code
versions, md5 of each CSV).
"""
import argparse
import csv
import glob
import hashlib
import json
import os

from phaseN.missions import CITIES, split

SPLITS = ("train", "cal", "test", "t1", "t3", "t5u")


def _md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(fleet, city, sp):
    """{(set_seed, idx, flight_seed): rows} of one split (one split at a time keeps memory small)."""
    got = {}
    for f in sorted(glob.glob(os.path.join(fleet, "*", "res", f"{city}_{sp}_*.part.jsonl"))):
        with open(f) as fh:
            for line in fh:
                try:
                    rs = json.loads(line)
                except json.JSONDecodeError:   # a half-written last line of an interrupted shard
                    continue
                if not rs:
                    continue
                k = (rs[0]["set_seed"], rs[0]["idx"], rs[0]["flight_seed"])
                d = got
                if k in d and json.dumps(d[k], sort_keys=True) != json.dumps(rs, sort_keys=True):
                    raise ValueError(f"{city}/{sp} mission {k} flown twice with different results ({f})")
                d[k] = rs
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fleet")
    ap.add_argument("--out", default="out/phaseN")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    man = {}
    for city in CITIES:
        for sp in SPLITS:
            ms = split(city, sp)
            exp = [(m["set_seed"], m["idx"], m["flight_seed"]) for m in ms]
            d = load(a.fleet, city, sp)
            miss, extra = set(exp) - set(d), set(d) - set(exp)
            if miss or extra:
                raise ValueError(f"{city}/{sp}: {len(miss)} missing, {len(extra)} unexpected missions")
            rows = [r for k in exp for r in d[k]]          # split order, candidates in flown order
            keys = sorted({k for r in rows for k in r})
            path = os.path.join(a.out, f"{city}_{sp}.csv")
            with open(path, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=keys)
                w.writeheader()
                w.writerows(rows)
            man[f"{city}_{sp}"] = dict(
                missions=len(exp), rows=len(rows), available=sum(1 for r in rows if r.get("available")),
                errors=sum(1 for r in rows if r.get("error")),
                code_versions=sorted({r.get("code_version") for r in rows}), md5=_md5(path))
            print(city, sp, man[f"{city}_{sp}"])
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)


if __name__ == "__main__":
    main()
