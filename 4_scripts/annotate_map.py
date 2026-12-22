"""
Draw an annotated map of the SUMO network: road names, junctions, signals,
landmarks, scale bar and a description box. Also writes a SUMO points-of-interest
file so the landmark labels show up inside sumo-gui.

Run (in the project folder, after build_iitd_network.py):
  pip install matplotlib
  python annotate_map.py                  # reads iitd/, writes iitd/network_map.png and iitd/landmarks.add.xml
  python annotate_map.py --folder iitd
Show landmarks in sumo-gui:
  sumo-gui -n iitd/iitd.net.xml -a iitd/landmarks.add.xml
"""
import argparse, csv, json, math, os
from collections import defaultdict
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe

ap = argparse.ArgumentParser()
ap.add_argument("--folder", default="iitd")
ap.add_argument("--title", default="Road network around IIT Delhi (SUMO model)")
ap.add_argument("--description", default=(
    "Area: south Delhi around IIT Delhi and Aurobindo Marg.\n"
    "Source: OpenStreetMap, converted with SUMO netconvert\n"
    "(left-hand traffic, guessed signals, main roads only).\n"
    "Used to simulate traffic and train speed forecasting models."))
args = ap.parse_args()
F = lambda name: os.path.join(args.folder, name)

# Landmarks (approximate positions). Edit or add your own: (label, lat, lon)
LANDMARKS = [
    ("IIT Delhi", 28.5450, 77.1926),
]

roads = json.load(open(F("roads.geojson")))["features"]
nodes = list(csv.DictReader(open(F("nodes.csv"))))

lat0 = sum(float(n["lat"]) for n in nodes) / len(nodes)
kx = math.cos(math.radians(lat0))  # shrink longitude so the map is not stretched

# group road pieces by name so each name is labelled once, on its longest piece
by_name = defaultdict(list)
for f in roads:
    by_name[f["properties"]["name"] or ""].append(f)
names = sorted(n for n in by_name if n)
palette = plt.cm.tab10.colors
color = {n: palette[i % 10] for i, n in enumerate(names)}

fig, ax = plt.subplots(figsize=(11, 10))
for name, feats in by_name.items():
    for f in feats:
        xs, ys = zip(*f["geometry"]["coordinates"])
        ax.plot(xs, ys, color=color.get(name, (.65, .65, .65)),
                lw=1.2 + 1.2 * f["properties"]["lanes"], solid_capstyle="round", zorder=2)

def seg_len(c):
    return sum(math.hypot((c[i+1][0]-c[i][0]) * kx, c[i+1][1]-c[i][1]) for i in range(len(c) - 1))

for name in names:
    longest = max(by_name[name], key=lambda f: seg_len(f["geometry"]["coordinates"]))
    c = longest["geometry"]["coordinates"]
    # label at the middle of the longest piece, rotated along the road
    half, run = seg_len(c) / 2, 0.0
    for i in range(len(c) - 1):
        d = math.hypot((c[i+1][0]-c[i][0]) * kx, c[i+1][1]-c[i][1])
        if run + d >= half or i == len(c) - 2:
            t = (half - run) / d if d else 0
            x = c[i][0] + t * (c[i+1][0] - c[i][0]); y = c[i][1] + t * (c[i+1][1] - c[i][1])
            ang = math.degrees(math.atan2(c[i+1][1]-c[i][1], (c[i+1][0]-c[i][0]) * kx))
            if ang > 90: ang -= 180
            if ang < -90: ang += 180
            break
        run += d
    ax.text(x, y, name, rotation=ang, rotation_mode="anchor", ha="center", va="bottom",
            fontsize=9, fontweight="bold", color="black", zorder=6,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")])

junc = [n for n in nodes if n["is_junction"] == "1"]
for n in junc:
    sig = n["traffic_light"] == "1"
    ax.plot(float(n["lon"]), float(n["lat"]), "o", ms=8 if sig else 5,
            mfc="red" if sig else "white", mec="black", zorder=5)

for label, lat, lon in LANDMARKS:
    ax.plot(lon, lat, marker="*", ms=16, color="gold", mec="black", zorder=7)
    ax.text(lon, lat, "  " + label, fontsize=11, fontweight="bold", va="center", zorder=7,
            path_effects=[pe.withStroke(linewidth=3, foreground="white")])

# scale bar (500 m) and north arrow
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
m_per_deg_lon = 111320 * kx
bar = 500 / m_per_deg_lon
bx, by = x0 + 0.04 * (x1 - x0), y0 + 0.04 * (y1 - y0)
ax.plot([bx, bx + bar], [by, by], "k-", lw=3); ax.text(bx + bar / 2, by, "500 m\n", ha="center", va="bottom", fontsize=9)
ax.annotate("N", xy=(x1 - 0.04 * (x1 - x0), y1 - 0.04 * (y1 - y0)),
            xytext=(x1 - 0.04 * (x1 - x0), y1 - 0.12 * (y1 - y0)),
            arrowprops=dict(arrowstyle="-|>", lw=2, color="k"), ha="center", fontsize=13, fontweight="bold")

stats = (f"{len(junc)} junctions ({sum(n['traffic_light'] == '1' for n in junc)} with signals), "
         f"{len(roads)} one-way road segments")
ax.text(0.01, 0.84, args.description + "\n" + stats, transform=ax.transAxes, ha="left", va="top",
        fontsize=9, bbox=dict(boxstyle="round", fc="white", ec="0.6", alpha=.95), zorder=8)
legend = [Line2D([0], [0], marker="o", color="w", mfc="red", mec="k", ms=8, label="junction with traffic signal"),
          Line2D([0], [0], marker="o", color="w", mfc="white", mec="k", ms=5, label="junction"),
          Line2D([0], [0], color=(.65, .65, .65), lw=3, label="unnamed link / ramp"),
          Line2D([0], [0], marker="*", color="w", mfc="gold", mec="k", ms=14, label="landmark (approx.)")]
ax.legend(handles=legend, loc="upper left", fontsize=9)
ax.set_aspect(1 / kx); ax.set_title(args.title, fontsize=14, fontweight="bold")
ax.set_xlabel("longitude"); ax.set_ylabel("latitude"); ax.grid(alpha=.2)
plt.tight_layout()
out_png = F("network_map.png"); plt.savefig(out_png, dpi=130)

with open(F("landmarks.add.xml"), "w", encoding="utf-8") as f:
    f.write("<additional>\n")
    for i, (label, lat, lon) in enumerate(LANDMARKS):
        f.write(f'  <poi id="{label}" type="landmark" color="255,200,0" layer="10" lon="{lon}" lat="{lat}" width="40" height="40"/>\n')
    f.write("</additional>\n")
print(f"Saved {out_png} and {F('landmarks.add.xml')}")
