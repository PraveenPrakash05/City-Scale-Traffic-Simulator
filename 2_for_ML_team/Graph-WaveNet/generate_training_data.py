"""
Turn IITD SUMO traffic CSVs into Graph WaveNet train/val/test files.

Adapted from the Graph-WaveNet generate_training_data.py (which reads METR-LA .h5).

Each CSV file (and each value of a `day` column, if present) is one independent
simulation "run". A window never crosses two runs.
  * 3 or more runs : whole runs are assigned to train / val / test.
  * 1 or 2 runs    : each run is split by time. The 5 TARGET steps of a window lie
                     fully inside one split, so no target is shared between splits.

Outputs in --output_dir:
  train.npz val.npz test.npz   x [S, 15, N, F], y [S, 5, N, 4] (raw units), y_event [S, 5, N]
  adj_mx.pkl                   (sensor_ids, sensor_id_to_ind, adj_mx), same as Graph-WaveNet
  meta.json                    feature names, target names, edge order, interval
"""
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function
from __future__ import unicode_literals

import argparse
import glob
import json
import os
import pickle

import numpy as np
import pandas as pd

BASE_FEATURES = ['speed_kmh', 'flow_veh_hr', 'density_veh_km', 'occupancy_pct',
                 'congestion_ratio', 'time_of_day']
EVENT_FEATURES = ['is_closed', 'is_slowdown', 'is_hotspot_area']
TARGETS = ['speed_kmh', 'flow_veh_hr', 'density_veh_km', 'congestion_ratio']


def load_runs(paths, edge_ids, speed_limits, features, interval_min=None):
    """Return (list of runs, interval_min). A run is a dict: name, data [T,N,F], event [T,N], time [T]."""
    files = []
    for p in paths:
        found = sorted(glob.glob(os.path.join(p, '*.csv'))) if os.path.isdir(p) else [p]
        files.extend(found)
    if not files:
        raise SystemExit('No CSV files found in: %s' % paths)

    runs, intervals = [], set()
    for path in files:
        df = pd.read_csv(path, dtype={'edge_id': str})
        missing_edges = set(edge_ids) - set(df.edge_id)
        extra_edges = set(df.edge_id) - set(edge_ids)
        if missing_edges or extra_edges:
            raise SystemExit('%s does not match the road graph: %d roads missing, %d unknown'
                             % (path, len(missing_edges), len(extra_edges)))
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        groups = df.groupby('day', sort=True) if 'day' in df.columns else [(None, df)]
        for day, g in groups:
            times = pd.DatetimeIndex(np.sort(g['timestamp'].unique()))
            if len(times) < 2:
                raise SystemExit('%s has fewer than 2 time steps' % path)
            steps = np.unique(np.diff(times.values) / np.timedelta64(1, 'm'))
            if len(steps) != 1:
                raise SystemExit('%s has gaps or uneven time steps: %s minutes' % (path, steps))
            intervals.add(float(steps[0]))
            step_min = float(steps[0])

            def table(col):
                t = g.pivot(index='timestamp', columns='edge_id', values=col)
                return t.reindex(index=times, columns=edge_ids)

            cols = {}
            cols['speed_kmh'] = table('speed_kmh')
            cols['flow_veh_hr'] = (table('flow_veh_hr') if 'flow_veh_hr' in g.columns
                                   else table('count') * 60.0 / step_min)
            cols['density_veh_km'] = table('density_veh_km')
            cols['occupancy_pct'] = table('occupancy_pct')
            if 'congestion_ratio' in g.columns:
                cols['congestion_ratio'] = table('congestion_ratio')
            else:
                cols['congestion_ratio'] = (1.0 - cols['speed_kmh'] / speed_limits).clip(0.0, 1.0)
            tod = (times - times.normalize()) / pd.Timedelta(days=1)
            cols['time_of_day'] = pd.DataFrame(
                np.repeat(np.asarray(tod, dtype=np.float32)[:, None], len(edge_ids), axis=1),
                index=times, columns=edge_ids)
            for c in EVENT_FEATURES:
                cols[c] = (table(c) if c in g.columns
                           else pd.DataFrame(0.0, index=times, columns=edge_ids))

            data = np.stack([cols[f].values for f in features], axis=-1).astype(np.float32)
            event = np.stack([cols[f].values for f in EVENT_FEATURES], axis=-1)
            name = os.path.basename(path) + ('' if day is None else ':day%s' % day)
            runs.append({'name': name, 'data': data,
                         'event': (np.nan_to_num(event) > 0).any(-1), 'time': times})

    if len(intervals) != 1:
        raise SystemExit('All runs need the same sampling interval, found %s' % intervals)
    found = intervals.pop()
    if interval_min is not None and found != interval_min:
        raise SystemExit('Data is sampled every %s min but the model expects %s min' % (found, interval_min))
    return runs, found


def fill_inputs(x):
    """Forward-fill missing readings along time (past values only); leftovers become 0."""
    x = x.copy()
    for t in range(1, x.shape[0]):
        gap = np.isnan(x[t])
        x[t][gap] = x[t - 1][gap]
    return np.nan_to_num(x)


def make_windows(run, starts, seq_x, seq_y, target_idx):
    filled = fill_inputs(run['data'])
    x = np.stack([filled[s:s + seq_x] for s in starts])
    # targets keep NaN where a reading is missing; the loss ignores those cells
    y = np.stack([run['data'][s + seq_x:s + seq_x + seq_y][..., target_idx] for s in starts])
    y_event = np.stack([run['event'][s + seq_x:s + seq_x + seq_y] for s in starts])
    t = np.array([str(run['time'][s + seq_x - 1]) for s in starts])
    return x, y, y_event, t


def split_windows(runs, seq_x, seq_y, train_frac, val_frac, seed):
    """Return {split: [(run, [window starts])]}."""
    span = seq_x + seq_y
    out = {'train': [], 'val': [], 'test': []}
    if len(runs) >= 3:
        order = np.random.RandomState(seed).permutation(len(runs))
        n_test = max(1, int(round(len(runs) * (1 - train_frac - val_frac))))
        n_val = max(1, int(round(len(runs) * val_frac)))
        groups = {'test': order[:n_test], 'val': order[n_test:n_test + n_val],
                  'train': order[n_test + n_val:]}
        for split, idx in groups.items():
            for i in sorted(idx):
                n = len(runs[i]['time']) - span + 1
                if n > 0:
                    out[split].append((runs[i], list(range(n))))
        print('Split by whole runs:', {k: [r['name'] for r, _ in v] for k, v in out.items()})
    else:
        for run in runs:
            T = len(run['time'])
            t1, t2 = int(round(T * train_frac)), int(round(T * (train_frac + val_frac)))
            bounds = {'train': (0, t1), 'val': (t1, t2), 'test': (t2, T)}
            for split, (lo, hi) in bounds.items():
                starts = [s for s in range(0, T - span + 1)
                          if s + seq_x >= lo and s + span <= hi]
                if starts:
                    out[split].append((run, starts))
        print('Only %d run(s): split by time inside each run.' % len(runs))
    return out


def generate_iitd(args):
    adj_file = np.load(args.adj_npz, allow_pickle=True)
    edge_ids = [str(e) for e in adj_file['edge_ids']]
    adj = adj_file['adj_mx'].astype(np.float32)

    road = pd.read_csv(args.edges_csv, dtype={'edge_id': str}).set_index('edge_id')
    speed_limits = road.loc[edge_ids, 'speed_limit_kmh']

    features = list(BASE_FEATURES) + ([] if args.no_events else EVENT_FEATURES)
    runs, interval = load_runs(args.traffic_csv, edge_ids, speed_limits, features)
    target_idx = [features.index(t) for t in TARGETS]
    splits = split_windows(runs, args.seq_length_x, args.seq_length_y,
                           args.train_frac, args.val_frac, args.seed)

    os.makedirs(args.output_dir, exist_ok=True)
    for cat, parts in splits.items():
        if not parts:
            raise SystemExit('No windows for the %s split: the runs are too short.' % cat)
        arrays = [make_windows(r, s, args.seq_length_x, args.seq_length_y, target_idx)
                  for r, s in parts]
        x, y, y_event, t = [np.concatenate(a, axis=0) for a in zip(*arrays)]
        print(cat, 'x:', x.shape, 'y:', y.shape)
        np.savez_compressed(os.path.join(args.output_dir, cat + '.npz'),
                            x=x, y=y, y_event=y_event, t=t)

    with open(os.path.join(args.output_dir, 'adj_mx.pkl'), 'wb') as f:
        pickle.dump((edge_ids, {e: i for i, e in enumerate(edge_ids)}, adj), f)
    meta = {'features': features, 'targets': TARGETS, 'edge_ids': edge_ids,
            'speed_limit_kmh': [float(v) for v in speed_limits], 'interval_min': interval,
            'seq_length_x': args.seq_length_x, 'seq_length_y': args.seq_length_y,
            'num_runs': len(runs)}
    with open(os.path.join(args.output_dir, 'meta.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print('Saved to', args.output_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--traffic_csv', nargs='+',
                        default=['../sample_data/iitd_1min/traffic_1h_1min.csv'],
                        help='one or more CSV files, or folders of CSV files (one file per run)')
    parser.add_argument('--adj_npz', default='../sample_data/iitd_1min/adj_mx.npz')
    parser.add_argument('--edges_csv', default='../edges.csv', help='used for speed limits')
    parser.add_argument('--output_dir', default='data/IITD-1min')
    parser.add_argument('--seq_length_x', type=int, default=15, help='history steps')
    parser.add_argument('--seq_length_y', type=int, default=5, help='forecast steps')
    parser.add_argument('--train_frac', type=float, default=0.7)
    parser.add_argument('--val_frac', type=float, default=0.1)
    parser.add_argument('--no_events', action='store_true', help='do not use event flags as inputs')
    parser.add_argument('--seed', type=int, default=0, help='run-to-split assignment')
    generate_iitd(parser.parse_args())
