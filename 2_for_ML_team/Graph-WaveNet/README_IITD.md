# Graph WaveNet on the IIT Delhi road graph

Based on https://github.com/nnzhan/Graph-WaveNet (commit 6b162e8, MIT licence).
Node = one road segment (`edge_id`, 52 of them). Input = last 15 steps, output = next 5 steps.

## Setup
Run everything from this folder (`2_for_ML_team/Graph-WaveNet`). Python 3.9+.

    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt

## A. Your 1-hour, 1-minute sample (pipeline check only)

    python generate_training_data.py
    python train.py --gcn_bool --addaptadj --randomadj
    python test.py
    python predict.py                                  # predictions.csv, with actual values
    python predict.py --mode latest --out latest.csv   # next 5 minutes after the last row

## B. The 7-day, 5-minute file (enough data to see learning; 15 steps = 75 min, 5 = 25 min)

    python generate_training_data.py --traffic_csv ../sample_data/traffic_5min.csv --output_dir data/IITD-5min
    python train.py --data data/IITD-5min --save garage/iitd5 --gcn_bool --addaptadj --randomadj --batch_size 32 --epochs 30 --patience 8
    python test.py --data data/IITD-5min --checkpoint garage/iitd5/best.pth
    python predict.py --checkpoint garage/iitd5/best.pth --traffic_csv ../sample_data/traffic_5min.csv --out predictions_5min.csv

## C. Real training: many 1-minute simulation runs
Put one CSV per run (same columns as `traffic_1h_1min.csv`) in one folder, e.g. `../sample_data/runs/`.

    python generate_training_data.py --traffic_csv ../sample_data/runs --output_dir data/IITD-runs
    python train.py --data data/IITD-runs --save garage/runs --gcn_bool --addaptadj --randomadj --batch_size 64
    python test.py --data data/IITD-runs --checkpoint garage/runs/best.pth

With 3 or more runs, whole runs are assigned to train/val/test (70/10/20). Vary between runs:
random seed, start time across the whole day, demand level, weekday/weekend, and which roads
get closures, slowdowns and hotspots, and when.

Useful switches: `--device cpu|cuda:0`, `--no_events` (data step), `--blocks` (receptive field
is 1 + 3 x blocks and must be at least history + 1).

## Changes from the original code
| File | Change | Why |
|---|---|---|
| `model.py` | three `nn.Conv1d` -> `nn.Conv2d` | the original crashes on current PyTorch |
| `engine.py`, `train.py` | `blocks=5` (was 4) | with 15 input steps, 4 blocks leave 4 time slots instead of 1 |
| `engine.py` | 4 targets x 5 steps output | original predicts speed only |
| `engine.py` | mask NaN only, loss in standardised units | original ignores zeros; here zero flow or speed is real |
| `util.py` | each feature standardised from train data; last partial batch kept | original scales the first feature only |
| `generate_training_data.py` | reads SUMO CSVs; windows never cross runs | original reads METR-LA `.h5` |
| `train.py` | seed, early stopping, one `best.pth` | reproducible |
| `test.py` | three baselines, per-target and per-horizon metrics | to judge whether the model adds anything |
| `predict.py` | new | CSV keyed by `edge_id` for the website |

`model.py`'s layer design is unchanged. The adjacency matrix is your `adj_mx.npz`.
These scripts are now IITD-specific; use the upstream repository for METR-LA / PEMS-BAY.

## Inputs
speed, flow, density, occupancy, congestion ratio, time of day, plus `is_closed`,
`is_slowdown`, `is_hotspot_area` (history only). The paper itself used only speed and time of day.
