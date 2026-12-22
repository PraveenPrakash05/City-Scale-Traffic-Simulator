# IIT Delhi road network (SUMO), version 1

![Network map](network_map.png)

## What it is
A SUMO road network of south Delhi around IIT Delhi, built from OpenStreetMap.

- **Roads:** Aurobindo Marg, Shaheed Jeet Singh Marg, Basant Kaur Marg, Pandit Trilok Chandra Sharma Marg, plus ramps
- **Size:** 18 junctions (8 with traffic signals), 52 one-way road segments
- **Settings:** left-hand traffic, guessed signals, Delhi speed limits (trunk 60, primary 50, secondary 40 km/h)

## Folders

| Folder | For | Contents |
|---|---|---|
| `1_for_SUMO_Arya/` | data generation | `iitd.net.xml` (the network to simulate on), `build_20node.py` (optional starting point for generating traffic) |
| `2_for_ML_team/` | ML models | `edges.csv`, `nodes.csv`, `edge_adjacency.csv` (the road graph), `sample_data/traffic_5min.csv` (7-day test data) |
| `3_for_Website_Pranay/` | website map | `roads.geojson` (road shapes in lat/lon, one line per `edge_id`), `nodes.csv` |
| `4_scripts/` | rebuilding | `build_iitd_network.py`, `annotate_map.py`, `build_20node.py` |
| `5_raw_map/` | rebuilding | `iitd.osm`, the OpenStreetMap download |
| `network_map.png` | report / slides | Annotated map |

**File columns**
- `nodes.csv`: `node_id, lat, lon, degree, is_junction, traffic_light`
- `edges.csv`: `edge_id, name, from_node, to_node, length_m, lanes, speed_limit_kmh`
- `edge_adjacency.csv`: `from_edge, to_edge` (traffic on road A flows into road B)
- `traffic_5min.csv`: `day, date, timestamp, edge_id, speed_kmh, count, occupancy_pct, density_veh_km`

**`edge_id` is the shared key.** Simulation data, ML predictions and the website map all join on it. If the network is rebuilt, the IDs can change, so a new version will be announced.

## Test run
A 7-day test simulation (`2_for_ML_team/sample_data/traffic_5min.csv`) ran cleanly at `--peak-veh-per-hour 600`. Weekday rush hours drop average speed from about 47 km/h to 11 to 14 km/h around 8 am and 6 pm, and weekends are flatter. At 1500 vehicles per hour the network gridlocks, so start at 500 to 600.

## Known issues (to fix in netedit)
- Some trips have no route ("No connection between edge ..."): a few roads are not connected in every direction.
- Some vehicles teleport with "wrong lane" at junctions: lane connections need checking.
- Junctions near the Aurobindo Marg / Pandit Trilok Chandra Sharma Marg crossing are split into several small nodes.

## Rebuild
The files in this folder are the **v1 master copy**. Use them as they are.
The scripts in `4_scripts/` have since been updated: by default they now build the
Outer Ring Road / IIT Flyover area (21 junctions), so rebuilding gives a different
network with different `edge_id`s. Only rebuild when making version 2.
```
pip install eclipse-sumo sumolib pyproj matplotlib
python build_iitd_network.py --osm-file 5_raw_map/iitd.osm
python annotate_map.py
```
The team should decide whether to keep this area or switch to the 21-junction version.
