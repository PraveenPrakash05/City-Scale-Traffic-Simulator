"""
Run a trained model on a traffic CSV and write predictions keyed by edge_id
(for the website).

  --mode replay : forecast from every possible time, with actual values alongside
  --mode latest : forecast the steps after the last row of the file (no actuals)
"""
import argparse
import os
import numpy as np
import pandas as pd
import torch

from generate_training_data import load_runs, fill_inputs
from test import load_model, predict

parser = argparse.ArgumentParser()
parser.add_argument('--device', type=str, default='cpu')
parser.add_argument('--checkpoint', type=str, default='./garage/iitd/best.pth')
parser.add_argument('--traffic_csv', nargs='+', default=['../sample_data/iitd_1min/traffic_1h_1min.csv'])
parser.add_argument('--mode', choices=['replay', 'latest'], default='replay')
parser.add_argument('--out', type=str, default='predictions.csv')


def main():
    args = parser.parse_args()
    device = torch.device(args.device)
    model, ck = load_model(args.checkpoint, device)
    meta = ck['meta']
    edge_ids, features, targets = meta['edge_ids'], meta['features'], meta['targets']
    seq_x, H, step = meta['seq_length_x'], meta['seq_length_y'], meta['interval_min']
    limits = pd.Series(meta['speed_limit_kmh'], index=edge_ids)
    runs, _ = load_runs(args.traffic_csv, edge_ids, limits, features, interval_min=step)
    idx = [features.index(t) for t in targets]
    mean, std = np.array(ck['x_mean'], np.float32), np.array(ck['x_std'], np.float32)

    frames = []
    for run in runs:
        T = len(run['time'])
        if T < seq_x:
            raise SystemExit('%s has %d steps, need at least %d' % (run['name'], T, seq_x))
        last = [T - seq_x] if args.mode == 'latest' else list(range(0, T - seq_x - H + 1))
        if not last:
            raise SystemExit('%s is too short for replay mode; use --mode latest' % run['name'])
        filled = fill_inputs(run['data'])
        x = np.stack([filled[s:s + seq_x] for s in last])
        pred = predict(model, ck, (x - mean) / std, device)          # [S, H, N, targets]
        S, _, N, _ = pred.shape
        issued = pd.DatetimeIndex([run['time'][s + seq_x - 1] for s in last])
        horizon = (np.arange(1, H + 1) * step).astype(int)
        df = pd.DataFrame({
            'run': run['name'],
            'issued_at': np.repeat(issued, H * N),
            'horizon_min': np.tile(np.repeat(horizon, N), S),
            'edge_id': np.tile(edge_ids, S * H),
        })
        df['target_time'] = df.issued_at + pd.to_timedelta(df.horizon_min, unit='m')
        for k, name in enumerate(targets):
            df['pred_' + name] = pred[..., k].reshape(-1).round(3)
        if args.mode == 'replay':
            actual = np.stack([run['data'][s + seq_x:s + seq_x + H][..., idx] for s in last])
            for k, name in enumerate(targets):
                df['actual_' + name] = actual[..., k].reshape(-1).round(3)
        frames.append(df)

    out = pd.concat(frames, ignore_index=True)
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    out.to_csv(args.out, index=False)
    print('Wrote %d rows to %s' % (len(out), args.out))


if __name__ == '__main__':
    main()
