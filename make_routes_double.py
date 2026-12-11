"""Generate a double-intersection route file: heavy corridor, lighter side roads.

    python make_routes_double.py                       # corridor 600, side roads 200 veh/h per origin
    python make_routes_double.py --major 450 --minor 150

Reuses the 30 routes defined in nets/double/flow.rou.xml. Each origin road gets a total
rate (corridor origins A and F: --major; side origins C, D, G, H: --minor), split evenly
over the routes that start there. Writes routes/double_rush.rou.xml.
"""
import argparse
import os
import xml.etree.ElementTree as ET
from collections import defaultdict

SHIPPED = "nets/double/flow.rou.xml"
CORRIDOR = ("A", "H")   # origins on the main road; C, D, G, H are the side roads
DURATION = 3600

p = argparse.ArgumentParser()
p.add_argument("--major", type=float, default=600, help="veh/h from EACH corridor origin (A, H)")
p.add_argument("--minor", type=float, default=200, help="veh/h from EACH side origin (C, D, G, F)")
p.add_argument("--out", default="routes/double_rush.rou.xml")
args = p.parse_args()

root = ET.parse(SHIPPED).getroot()
routes = {r.get("id"): r.get("edges") for r in root.iter("route")}
by_origin = defaultdict(list)
for rid in routes:
    by_origin[rid[0]].append(rid)    # route ids are origin letter + destination letter

lines = ["<routes>", '    <vType id="car" vClass="passenger"/>']
for rid, edges in routes.items():
    lines.append(f'    <route id="r_{rid}" edges="{edges}"/>')
for origin, rids in sorted(by_origin.items()):
    rate = args.major if origin in CORRIDOR else args.minor
    prob = rate / 3600 / len(rids)
    for rid in rids:
        lines.append(f'    <flow id="f_{rid}" type="car" route="r_{rid}" begin="0" end="{DURATION}" '
                     f'probability="{prob:.6f}" departLane="best" departSpeed="max"/>')
lines.append("</routes>")

os.makedirs(os.path.dirname(args.out), exist_ok=True)
with open(args.out, "w") as f:
    f.write("\n".join(lines) + "\n")
total = 2 * args.major + 4 * args.minor
print(f"Wrote {args.out}: corridor {args.major:.0f} veh/h x2 origins, "
      f"side roads {args.minor:.0f} veh/h x4 origins, total {total:.0f} veh/h")