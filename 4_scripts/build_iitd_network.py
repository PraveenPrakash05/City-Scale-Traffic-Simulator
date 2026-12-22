"""
Build a SUMO road network for the area around IIT Delhi from OpenStreetMap.

Steps
  1. Downloads the OpenStreetMap data for a small box around IIT Delhi (Overpass API).
  2. Converts it with netconvert using Delhi settings: left-hand traffic, guessed
     traffic signals, merged junction clusters, main roads only.
  3. Reports how many real junctions (3+ roads meeting) the network has,
     so you can tune the box or road level to get about 20.
  4. Exports files for the rest of the team:
       iitd/iitd.net.xml          SUMO network (for simulation; open in netedit to clean up)
       iitd/roads.geojson         road shapes in lat/lon (for the website map)
       iitd/nodes.csv             junctions: node_id, lat, lon, degree, is_junction
       iitd/edges.csv             roads: edge_id, name, from_node, to_node, length_m, lanes, speed_limit_kmh
       iitd/edge_adjacency.csv    road A feeds road B (for graph ML models)

Run
  pip install eclipse-sumo sumolib pyproj
  python build_iitd_network.py                       # default: ~21 junctions around IIT Delhi
  python build_iitd_network.py --osm-file iitd/iitd.osm   # reuse the map you already downloaded
  python build_iitd_network.py --clip 77.185,28.537,77.208,28.555   # bigger area (west,south,east,north)
  python build_iitd_network.py --roads main          # main roads only (fewer junctions)
  python build_iitd_network.py --osm-file map.osm    # use an .osm file you exported yourself
Then look at it:  sumo-gui -n iitd/iitd.net.xml   or   netedit iitd/iitd.net.xml
"""
import argparse, csv, json, os, shutil, subprocess, sys, urllib.request, urllib.parse

try:
    import sumo
    SUMO_HOME = sumo.SUMO_HOME
except ImportError:
    SUMO_HOME = os.environ.get("SUMO_HOME")
if not SUMO_HOME:
    sys.exit("SUMO not found. Run: pip install eclipse-sumo sumolib")
import sumolib
try:
    import pyproj  # needed to convert map coordinates to lat/lon
except ImportError:
    sys.exit("Please run: pip install pyproj")

def tool(name):
    for c in (os.path.join(SUMO_HOME, "bin", name), os.path.join(SUMO_HOME, "bin", name + ".exe"), shutil.which(name)):
        if c and os.path.exists(c):
            return c
    sys.exit(f"Could not find {name}")

ROAD_LEVELS = {
    "main": ["trunk", "primary", "secondary"],
    "more": ["trunk", "primary", "secondary", "tertiary"],
    "all":  ["trunk", "primary", "secondary", "tertiary", "residential", "unclassified"],
}

ap = argparse.ArgumentParser()
# rough box around IIT Delhi: Outer Ring Road (north), Aurobindo Marg (east), Mehrauli side (south)
ap.add_argument("--bbox", default="77.180,28.530,77.210,28.558", help="west,south,east,north in degrees")
ap.add_argument("--clip", default="77.1865,28.5395,77.205,28.553",
                help="keep only roads inside this smaller box (west,south,east,north); default gives ~21 junctions "
                     "around IIT Delhi: Outer Ring Road / IIT Flyover, Aurobindo Marg and the roads between")
ap.add_argument("--roads", choices=ROAD_LEVELS, default="more")
ap.add_argument("--osm-file", help="use this .osm file instead of downloading")
ap.add_argument("--out", default="iitd")
args = ap.parse_args()
os.makedirs(args.out, exist_ok=True)

# ---------- 1. download ----------
osm = args.osm_file or os.path.join(args.out, "iitd.osm")
if not args.osm_file:
    w, s, e, n = [float(v) for v in args.bbox.split(",")]
    query = f'[out:xml][timeout:60];(way["highway"]({s},{w},{n},{e}););(._;>;);out body;'
    import time
    servers = ["https://overpass-api.de/api/interpreter",          # main server (often busy)
               "https://overpass.kumi.systems/api/interpreter",    # backups
               "https://overpass.private.coffee/api/interpreter",
               "https://maps.mail.ru/osm/tools/overpass/api/interpreter"]
    data = None
    for attempt in range(2):
        for srv in servers:
            print(f"Downloading OpenStreetMap data from {srv.split('/')[2]} ...")
            try:
                req = urllib.request.Request(srv + "?data=" + urllib.parse.quote(query),
                                             headers={"User-Agent": "iitd-cornerstone-traffic-project"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = r.read()
                if b"<way" in data:
                    break
                print("  got an empty answer, trying the next server"); data = None
            except Exception as ex:
                print(f"  failed ({ex}), trying the next server")
        if data:
            break
        print("All servers busy, waiting 20 s and trying again ..."); time.sleep(20)
    if not data:
        sys.exit("Could not download the map. Export it by hand from openstreetmap.org "
                 "(Export button, then 'Manually select a different area'), save it as map.osm "
                 "in this folder and run:  python build_iitd_network.py --osm-file map.osm")
    with open(osm, "wb") as f:
        f.write(data)
    print(f"  saved {osm} ({os.path.getsize(osm) / 1e6:.1f} MB)")

# ---------- 2. convert ----------
types = []
for t in ROAD_LEVELS[args.roads]:
    types += [f"highway.{t}", f"highway.{t}_link"]
# Delhi-like default speed limits (km/h) per road type; real OSM maxspeed tags still win
SPEEDS = {"trunk": 60, "primary": 50, "secondary": 40, "tertiary": 30, "residential": 25, "unclassified": 25}
PRIO = {"trunk": 14, "primary": 12, "secondary": 11, "tertiary": 10, "residential": 4, "unclassified": 5}
typemap = os.path.join(args.out, "delhi_types.typ.xml")
with open(typemap, "w") as f:
    f.write("<types>\n")
    for t, v in SPEEDS.items():
        for suffix, factor in (("", 1.0), ("_link", 0.8)):
            f.write(f'  <type id="highway.{t}{suffix}" priority="{PRIO[t] - (suffix != "")}" numLanes="{2 if t in ("trunk", "primary") and not suffix else 1}" '
                    f'speed="{v * factor / 3.6:.2f}" oneway="false" '
                    f'disallow="pedestrian tram rail_urban rail rail_electric rail_fast ship"/>\n')
    f.write("</types>\n")
net_file = os.path.join(args.out, "iitd.net.xml")
cmd = [tool("netconvert"), "--osm-files", osm, "-o", net_file, "--type-files", typemap,
       "--lefthand", "true",                       # India drives on the left
       "--keep-edges.by-type", ",".join(types),     # only the chosen road levels
       "--remove-edges.isolated", "true",
       "--keep-edges.components", "1",              # keep only the largest connected piece
       "--keep-edges.in-geo-boundary", args.clip,   # clip to the smaller box
       "--geometry.remove", "true", "--edges.join", "true",
       "--roundabouts.guess", "true", "--ramps.guess", "true",
       "--junctions.join", "true", "--junctions.join-dist", "25",
       "--tls.guess-signals", "true", "--tls.guess", "true", "--tls.guess.threshold", "30", "--tls.discard-simple", "true", "--tls.join", "true",
       "--tls.default-type", "actuated",
       "--output.street-names", "true", "--output.original-names", "true",
       "--no-turnarounds", "true", "--no-warnings", "true"]
print("Converting with netconvert ...")
subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)

# ---------- 3. report ----------
net = sumolib.net.readNet(net_file)
edges = [e for e in net.getEdges() if e.getFunction() != "internal"]
nodes = net.getNodes()
def degree(nd):  # number of distinct neighbouring junctions
    nb = {e.getToNode().getID() for e in nd.getOutgoing()} | {e.getFromNode().getID() for e in nd.getIncoming()}
    nb.discard(nd.getID()); return len(nb)
real = [nd for nd in nodes if degree(nd) >= 3]
tls = [nd for nd in nodes if nd.getType().startswith("traffic_light")]
print(f"\nNetwork: {len(nodes)} nodes, {len(real)} real junctions (3+ roads), {len(tls)} with traffic lights, {len(edges)} one-way road segments")
if len(real) < 15:
    print("  -> fewer than ~20 junctions: try --roads more, or a bigger --bbox")
elif len(real) > 30:
    print("  -> more than ~20 junctions: try --roads main, or a smaller --bbox, or delete some in netedit")

# ---------- 4. export ----------
with open(os.path.join(args.out, "nodes.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["node_id", "lat", "lon", "degree", "is_junction", "traffic_light"])
    for nd in nodes:
        lon, lat = net.convertXY2LonLat(*nd.getCoord())
        wr.writerow([nd.getID(), round(lat, 6), round(lon, 6), degree(nd), int(degree(nd) >= 3), int(nd in tls)])
with open(os.path.join(args.out, "edges.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["edge_id", "name", "from_node", "to_node", "length_m", "lanes", "speed_limit_kmh"])
    for e in edges:
        wr.writerow([e.getID(), e.getName(), e.getFromNode().getID(), e.getToNode().getID(),
                     round(e.getLength(), 1), e.getLaneNumber(), round(e.getSpeed() * 3.6, 1)])
with open(os.path.join(args.out, "edge_adjacency.csv"), "w", newline="") as f:
    wr = csv.writer(f); wr.writerow(["from_edge", "to_edge"])
    for e in edges:
        for nxt in e.getOutgoing():
            if nxt.getFunction() != "internal":
                wr.writerow([e.getID(), nxt.getID()])
features = []
for e in edges:
    coords = [list(map(lambda v: round(v, 6), net.convertXY2LonLat(x, y))) for x, y in e.getShape()]
    features.append({"type": "Feature",
                     "geometry": {"type": "LineString", "coordinates": coords},
                     "properties": {"edge_id": e.getID(), "name": e.getName(), "lanes": e.getLaneNumber(),
                                    "speed_limit_kmh": round(e.getSpeed() * 3.6, 1)}})
with open(os.path.join(args.out, "roads.geojson"), "w") as f:
    json.dump({"type": "FeatureCollection", "features": features}, f)

named = sorted({e.getName() for e in edges if e.getName()})
print("Roads included:", ", ".join(named[:15]) + (" ..." if len(named) > 15 else ""))
print(f"\nFiles written to {args.out}/ : iitd.net.xml, roads.geojson, nodes.csv, edges.csv, edge_adjacency.csv")
print(f"Look at it:  {tool('sumo-gui')} -n {net_file}")
print(f"Simulate on it:  python build_20node.py --net {net_file} --days 7 --peak-veh-per-hour 600")
