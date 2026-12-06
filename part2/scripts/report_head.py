#!/usr/bin/env python3
"""Print the probe table for the discriminative head and apply the pre-registered test."""
import json
import sys

import numpy as np

FAMS = ["P1_scratch", "P2_blob", "P3_texture", "P4_strong"]
OFFICIAL = {"P1_scratch": 0.983, "P2_blob": 0.503, "P3_texture": 1.000, "P4_strong": 0.994}

d = json.load(open(sys.argv[1]))
per = {k: v for k, v in d["results"].items() if k.endswith("|probe")}

print(f"{'category':<12}" + "".join(f"{f[:11]:>13}" for f in FAMS))
for k, v in sorted(per.items()):
    print(f"{k.split('|')[0]:<12}" + "".join(f"{v[f]:>13.3f}" for f in FAMS))

m = {f: float(np.mean([v[f] for v in per.values()])) for f in FAMS}
print(f"{'MACRO':<12}" + "".join(f"{m[f]:>13.3f}" for f in FAMS))
print(f"{'official':<12}" + "".join(f"{OFFICIAL[f]:>13.3f}" for f in FAMS))

p2ok = m["P2_blob"] >= 0.80 and m["P2_blob"] >= OFFICIAL["P2_blob"] + 0.25
p4ok = m["P4_strong"] >= OFFICIAL["P4_strong"] - 0.05
print(f"\nP2 macro {m['P2_blob']:.3f} vs bar 0.80 / {OFFICIAL['P2_blob'] + 0.25:.3f} -> {'PASS' if p2ok else 'FAIL'}")
print(f"P4 macro {m['P4_strong']:.3f} vs bar >= {OFFICIAL['P4_strong'] - 0.05:.3f} -> {'PASS' if p4ok else 'FAIL'}")
print(f"MECHANISM {'SUPPORTED' if (p2ok and p4ok) else 'NOT SUPPORTED (report as a negative result)'}")
