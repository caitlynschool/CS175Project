"""
Generate route files for the single intersection (major/minor demand, 3 levels,
optional emergency vehicles).

Run from the CS175Project root:
    python make_routes.py                       # light / medium / rush, no emergency vehicles
    python make_routes.py --emergency 300       # also spawn one emergency vehicle every 300 s
    python make_routes.py --major vertical      # make the north-south road the major road
    python make_routes.py --ratio 4             # major:minor demand ratio (default 3)

Demand numbers are PER DIRECTION, in vehicles/hour. They are starting guesses:
calibrate them by running the fixed-timer baseline on each file.
"""
import argparse
import os
import xml.etree.ElementTree as ET

NET = "nets/2way-single-intersection/single-intersection.net.xml"

ROUTES = {
    "we": ["w_t", "t_e"],   # west -> east
    "ew": ["e_t", "t_w"],   # east -> west
    "ns": ["n_t", "t_s"],   # north -> south
    "sn": ["s_t", "t_n"],   # south -> north
}
HORIZONTAL = ["we", "ew"]
VERTICAL = ["ns", "sn"]

# Major-road vehicles/hour per direction. Minor = major / ratio.
LEVELS = {"light": 300, "medium": 500, "rush": 650}

DURATION = 3600  # seconds, matches NUM_SECONDS in common.py


def check_edges(net_path):
    tree = ET.parse(net_path)
    real = {e.get("id") for e in tree.getroot().iter("edge") if e.get("function") is None}
    needed = {e for edges in ROUTES.values() for e in edges}
    missing = needed - real
    if missing:
        raise SystemExit(
            f"These edge IDs are not in {net_path}: {sorted(missing)}\n"
            f"Edges that do exist: {sorted(real)}\n"
            f"Edit the ROUTES dict at the top of make_routes.py to match."
        )


def build(major_vph, minor_vph, major_axis, emergency_every):
    major = HORIZONTAL if major_axis == "horizontal" else VERTICAL
    minor = VERTICAL if major_axis == "horizontal" else HORIZONTAL

    out = ["<routes>"]
    out.append('    <vType id="car" vClass="passenger"/>')
    out.append('    <vType id="emergency" vClass="emergency" color="1,0,0" guiShape="emergency"/>')
    for rid, edges in ROUTES.items():
        out.append(f'    <route id="r_{rid}" edges="{" ".join(edges)}"/>')

    # Flows: random (Poisson-like) arrivals; SUMO's seed controls the randomness.
    for rid in major + minor:
        vph = major_vph if rid in major else minor_vph
        out.append(
            f'    <flow id="f_{rid}" type="car" route="r_{rid}" begin="0" end="{DURATION}" '
            f'probability="{vph / 3600:.5f}" departLane="best" departSpeed="max"/>'
        )

    # Emergency vehicles, spaced evenly, cycling through all four approaches.
    # They are listed after the flows (which begin at 0), so the file stays sorted by time.
    if emergency_every:
        cycle = ["we", "ns", "ew", "sn"]
        i = 0
        t = emergency_every
        while t < DURATION:
            rid = cycle[i % 4]
            out.append(
                f'    <vehicle id="emerg_{i}" type="emergency" route="r_{rid}" '
                f'depart="{t}" departSpeed="max"/>'
            )
            i += 1
            t += emergency_every
    out.append("</routes>")
    return "\n".join(out) + "\n"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--net", default=NET)
    p.add_argument("--major", choices=["horizontal", "vertical"], default="horizontal")
    p.add_argument("--ratio", type=float, default=3.0, help="major:minor demand ratio")
    p.add_argument("--emergency", type=int, default=0,
                   help="spawn an emergency vehicle every N seconds (0 = none)")
    p.add_argument("--outdir", default="routes")
    args = p.parse_args()

    check_edges(args.net)
    os.makedirs(args.outdir, exist_ok=True)

    for level, major_vph in LEVELS.items():
        minor_vph = round(major_vph / args.ratio)
        name = f"single_{level}"
        if args.major == "vertical":
            name += "_vertical"
        if args.emergency:
            name += "_emerg"
        path = os.path.join(args.outdir, name + ".rou.xml")
        with open(path, "w") as f:
            f.write(build(major_vph, minor_vph, args.major, args.emergency))
        print(f"{path}: major {major_vph} veh/h/direction, minor {minor_vph} veh/h/direction"
              + (f", emergency every {args.emergency} s" if args.emergency else ""))


if __name__ == "__main__":
    main()