"""
20-node toy road network for the traffic project (SUMO).

What it does
  1. Builds a 5 x 4 grid of junctions (20 nodes), 400 m blocks, 2 lanes, 50 km/h,
     traffic lights, left-hand traffic (as in India). One road pair is narrowed
     to 1 lane as a bottleneck.
  2. Generates traffic for several days: weekday morning and evening peaks,
     a different weekend pattern, random day-to-day variation, and a Delhi-like
     vehicle mix (cars, motorcycles, autos, buses).
  3. Runs SUMO one day at a time and records every road every 5 minutes.
  4. Writes the outputs the ML team and the website need:
       output/traffic_5min.csv   day, date, time, edge_id, speed_kmh, count, occupancy_pct, density_veh_km
       output/edges.csv          edge_id, from_node, to_node, length_m, lanes, speed_limit_kmh
       output/nodes.csv          node_id, x, y
       output/edge_adjacency.csv from_edge, to_edge   (road A feeds road B, for graph models)

Run
  pip install eclipse-sumo sumolib
  python build_20node.py --days 7          # add --gui to watch day 1 in sumo-gui
  python build_20node.py --net iitd/iitd.net.xml --days 7 --peak-veh-per-hour 1500
      (simulate on the IIT Delhi network from build_iitd_network.py; tune the demand
       so rush hours slow down without gridlock)
"""
import argparse, csv, os, shutil, subprocess, sys, datetime as dt
import xml.etree.ElementTree as ET
import numpy as np

# ---------- locate SUMO ----------
try:
    import sumo  # pip install eclipse-sumo
    SUMO_HOME = sumo.SUMO_HOME
except ImportError:
    SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    sys.exit("SUMO not found. Run: pip install eclipse-sumo sumolib")
BIN = os.path.join(SUMO_HOME, "bin")
def tool(name):
    for cand in (os.path.join(BIN, name), os.path.join(BIN, name + ".exe"), shutil.which(name)):
        if cand and os.path.exists(cand):
            return cand
    sys.exit(f"Could not find {name} in {BIN}")
import sumolib

ap = argparse.ArgumentParser()
ap.add_argument("--net", help="use an existing SUMO network (e.g. iitd/iitd.net.xml) instead of the 5x4 test grid")
ap.add_argument("--days", type=int, default=7, help="number of simulated days (Mon, Tue, ...)")
ap.add_argument("--start-date", default="2026-01-05", help="first simulated day (a Monday)")
ap.add_argument("--peak-veh-per-hour", type=float, default=6000, help="network-wide demand at the evening peak; much higher can gridlock")
ap.add_argument("--missing-rate", type=float, default=0.0, help="fraction of readings to blank out, e.g. 0.08")
ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--out", default="output")
ap.add_argument("--gui", action="store_true", help="open day 1 in sumo-gui instead of running all days")
args = ap.parse_args()
rng = np.random.default_rng(args.seed)
W = os.path.join(args.out, "sim")
os.makedirs(W, exist_ok=True)
run = lambda cmd: subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

# ---------- 1. network ----------
raw_net = os.path.join(W, "grid_raw.net.xml")
net_file = args.net or os.path.join(W, "grid20.net.xml")
if not args.net:
  run([tool("netgenerate"), "--grid", "--grid.x-number", "5", "--grid.y-number", "4",
     "--grid.length", "400", "--default.lanenumber", "2", "--default.speed", "13.89",
     "--tls.guess", "true", "--lefthand", "true", "--no-turnarounds", "true",
     "--seed", str(args.seed), "-o", raw_net])
  # bottleneck: narrow one central road pair to a single lane at 30 km/h
  patch = os.path.join(W, "bottleneck.edg.xml")
  with open(patch, "w") as f:
    f.write('<edges>\n  <edge id="B1C1" numLanes="1" speed="8.33"/>\n'
            '  <edge id="C1B1" numLanes="1" speed="8.33"/>\n</edges>\n')
  run([tool("netconvert"), "--sumo-net-file", raw_net, "--edge-files", patch,
     "--lefthand", "true", "-o", net_file])
net = sumolib.net.readNet(net_file)
edges = [e for e in net.getEdges() if e.getFunction() != "internal" and e.allows("passenger")]
nodes = net.getNodes()
print(f"Network: {len(nodes)} nodes, {len(edges)} one-way road segments")

# ---------- 2. demand ----------
# share of peak demand by hour (0-23)
WEEKDAY = [.06,.04,.03,.03,.05,.12,.35,.80,1.0,.65,.40,.38,.42,.40,.40,.50,.75,.95,1.0,.60,.35,.22,.14,.09]
WEEKEND = [.15,.10,.07,.05,.05,.08,.15,.25,.35,.45,.55,.60,.65,.65,.60,.60,.62,.65,.60,.50,.40,.32,.25,.18]
VTYPES = [  # id, share, attributes
    ("car",   .50, 'vClass="passenger" length="4.5" maxSpeed="20" accel="2.6" decel="4.5" sigma="0.5"'),
    ("moto",  .32, 'vClass="motorcycle" length="2.0" maxSpeed="20" accel="3.5" decel="6" sigma="0.6" minGap="1.0"'),
    ("auto",  .12, 'vClass="passenger" length="2.8" maxSpeed="13" accel="1.8" decel="4" sigma="0.6" minGap="1.5" color="0,0.6,0"'),
    ("bus",   .06, 'vClass="bus" length="12" maxSpeed="15" accel="1.2" decel="4" sigma="0.4" color="0,0,1"'),
]
# trips start/end on boundary roads more often (traffic entering/leaving the area)
def n_neighbours(nd):
    nb = {x.getToNode().getID() for x in nd.getOutgoing()} | {x.getFromNode().getID() for x in nd.getIncoming()}
    nb.discard(nd.getID()); return len(nb)
outer = [e for e in edges if n_neighbours(e.getFromNode()) <= 1]   # roads starting at the edge of the map
w_from = np.array([3.0 if e in outer else 1.0 for e in edges]); w_from /= w_from.sum()

def write_routes(path, weekend, day_scale):
    prof = WEEKEND if weekend else WEEKDAY
    trips = []
    for h in range(24):
        rate = args.peak_veh_per_hour * prof[h] * day_scale * rng.uniform(0.9, 1.1)  # veh/hour
        n = rng.poisson(rate)
        for t in np.sort(rng.uniform(h * 3600, (h + 1) * 3600, n)):
            a, b = rng.choice(len(edges), 2, replace=False, p=w_from)
            vt = rng.choice(len(VTYPES), p=[v[1] for v in VTYPES])
            trips.append((t, edges[a].getID(), edges[b].getID(), VTYPES[vt][0]))
    with open(path, "w") as f:
        f.write("<routes>\n")
        for vid, _, attrs in VTYPES:
            f.write(f'  <vType id="{vid}" {attrs}/>\n')
        for i, (t, a, b, vt) in enumerate(trips):
            f.write(f'  <trip id="{i}" type="{vt}" depart="{t:.1f}" from="{a}" to="{b}" departLane="best" departSpeed="max"/>\n')
        f.write("</routes>\n")
    return len(trips)

# ---------- 3. simulate each day ----------
add_file = os.path.join(W, "edgedata.add.xml")
start = dt.date.fromisoformat(args.start_date)
rows = []
speed_limit = {e.getID(): e.getSpeed() * 3.6 for e in edges}
for d in range(args.days):
    date = start + dt.timedelta(days=d)
    weekend = date.weekday() >= 5
    day_scale = rng.uniform(0.85, 1.15)  # some days are busier than others
    rou = os.path.join(W, f"day{d}.rou.xml")
    out_xml = os.path.join(W, f"day{d}_edgedata.xml")
    n = write_routes(rou, weekend, day_scale)
    with open(add_file, "w") as f:
        f.write(f'<additional>\n  <edgeData id="5min" period="300" file="{os.path.basename(out_xml)}" excludeEmpty="false"/>\n</additional>\n')
    cmd = [tool("sumo-gui" if args.gui else "sumo"), "-n", net_file, "-r", rou, "-a", add_file,
           "--begin", "0", "--end", "86400", "--seed", str(args.seed + d),
           "--time-to-teleport", "300", "--ignore-route-errors", "true",
           "--device.rerouting.probability", "0.3",
           "--no-step-log", "true", "--no-warnings", "true", "--duration-log.statistics", "false"]
    if args.gui:
        subprocess.run(cmd); sys.exit(0)
    run(cmd)
    for interval in ET.parse(out_xml).getroot().iter("interval"):
        t0 = int(float(interval.get("begin")))
        stamp = dt.datetime.combine(date, dt.time()) + dt.timedelta(seconds=t0)
        for e in interval.iter("edge"):
            eid = e.get("id")
            if eid.startswith(":"):
                continue
            entered = int(float(e.get("entered", 0)))
            sp = e.get("speed")
            rows.append([d, date.isoformat(), stamp.strftime("%Y-%m-%d %H:%M"), eid,
                         round(float(sp) * 3.6, 2) if sp else round(speed_limit[eid], 2),  # empty road = free flow
                         entered, round(float(e.get("occupancy", 0)), 2), round(float(e.get("density", 0)), 2)])
    print(f"Day {d + 1}/{args.days} {date:%a %Y-%m-%d}: {n} vehicles simulated")

# ---------- 4. write CSVs ----------
cols = ["day", "date", "timestamp", "edge_id", "speed_kmh", "count", "occupancy_pct", "density_veh_km"]
if args.missing_rate > 0:
    for r in rows:
        if rng.random() < args.missing_rate:
            r[4] = r[5] = r[6] = r[7] = ""
with open(os.path.join(args.out, "traffic_5min.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(cols); w.writerows(rows)
with open(os.path.join(args.out, "edges.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["edge_id", "from_node", "to_node", "length_m", "lanes", "speed_limit_kmh"])
    for e in edges:
        w.writerow([e.getID(), e.getFromNode().getID(), e.getToNode().getID(), round(e.getLength(), 1),
                    e.getLaneNumber(), round(e.getSpeed() * 3.6, 1)])
with open(os.path.join(args.out, "nodes.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["node_id", "x", "y"])
    for nd in nodes:
        x, y = nd.getCoord(); w.writerow([nd.getID(), round(x, 1), round(y, 1)])
with open(os.path.join(args.out, "edge_adjacency.csv"), "w", newline="") as f:
    w = csv.writer(f); w.writerow(["from_edge", "to_edge"])
    for e in edges:
        for nxt in e.getOutgoing():
            if not nxt.getID().startswith(":"):
                w.writerow([e.getID(), nxt.getID()])
print(f"Done. {len(rows)} rows -> {args.out}/traffic_5min.csv (+ edges.csv, nodes.csv, edge_adjacency.csv)")
