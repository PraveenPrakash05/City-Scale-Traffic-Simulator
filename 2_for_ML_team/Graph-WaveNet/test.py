"""Evaluate a trained model on the test split, next to simple baselines."""
import util
import argparse
import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from engine import build_model, forward

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='cpu',help='')
parser.add_argument('--data',type=str,default='data/IITD-1min',help='data path')
parser.add_argument('--checkpoint',type=str,default='./garage/iitd/best.pth',help='')
parser.add_argument('--plotheatmap',type=str,default='True',help='')

# values below this are left out of MAPE only (percentage error is meaningless near 0)
MAPE_MIN = {'speed_kmh': 1.0, 'flow_veh_hr': 1.0, 'density_veh_km': 1.0, 'congestion_ratio': 0.05}


def load_model(path, device):
    ck = torch.load(path, map_location=device, weights_only=True)
    supports = [s.to(device) for s in ck['supports']]
    num_nodes = len(ck['meta']['edge_ids'])
    adjinit = None if ck['config']['randomadj'] else supports[0]
    model = build_model(ck['config'], num_nodes, supports, device, aptinit=adjinit)
    model.load_state_dict(ck['state_dict'])
    model.eval()
    return model, ck


def predict(model, ck, x_std, device, batch_size=64):
    """x_std: standardised inputs [S, T, N, F] -> predictions in real units [S, H, N, targets]."""
    cfg, meta = ck['config'], ck['meta']
    idx = [meta['features'].index(t) for t in meta['targets']]
    mean = np.array(ck['x_mean'], dtype=np.float32)[idx]
    std = np.array(ck['x_std'], dtype=np.float32)[idx]
    out = []
    with torch.no_grad():
        for s in range(0, len(x_std), batch_size):
            xb = torch.tensor(x_std[s:s + batch_size], dtype=torch.float32).to(device)
            out.append(forward(model, xb, cfg['seq_length'], cfg['num_targets']).cpu().numpy())
    pred = np.concatenate(out) * std + mean
    pred = np.clip(pred, 0.0, None)     # traffic quantities cannot be negative
    c = meta['targets'].index('congestion_ratio')
    pred[..., c] = np.clip(pred[..., c], 0.0, 1.0)
    return pred


def scores(pred, real, name, cell_mask=None):
    ok = ~np.isnan(real)
    if cell_mask is not None:
        ok &= cell_mask
    if not ok.any():
        return np.nan, np.nan, np.nan
    err = pred[ok] - real[ok]
    big = real[ok] >= MAPE_MIN[name]
    mape = np.mean(np.abs(err[big]) / real[ok][big]) * 100 if big.any() else np.nan
    return np.mean(np.abs(err)), np.sqrt(np.mean(err ** 2)), mape


def main():
    args = parser.parse_args()
    device = torch.device(args.device)
    model, ck = load_model(args.checkpoint, device)
    meta = ck['meta']
    print('model load successfully')

    test = np.load(os.path.join(args.data, 'test.npz'))
    train = np.load(os.path.join(args.data, 'train.npz'))
    x_raw, real, y_event = test['x'], test['y'], test['y_event']
    x_std = (x_raw - np.array(ck['x_mean'], np.float32)) / np.array(ck['x_std'], np.float32)
    idx = [meta['features'].index(t) for t in meta['targets']]
    H = meta['seq_length_y']

    preds = {
        'GraphWaveNet': predict(model, ck, x_std, device),
        'LastValue': np.repeat(x_raw[:, -1:][..., idx], H, axis=1),
        'HistoryMean': np.repeat(x_raw[..., idx].mean(1, keepdims=True), H, axis=1),
        'RoadTrainMean': np.broadcast_to(np.nanmean(train['y'], axis=(0, 1)), real.shape),
    }

    rows = []
    for method, pred in preds.items():
        for k, name in enumerate(meta['targets']):
            for h in range(H):
                mae, rmse, mape = scores(pred[:, h, :, k], real[:, h, :, k], name)
                ev = scores(pred[:, h, :, k], real[:, h, :, k], name, y_event[:, h])[0]
                rows.append({'method': method, 'target': name,
                             'horizon_min': int(round((h + 1) * meta['interval_min'])),
                             'MAE': mae, 'RMSE': rmse, 'MAPE_pct': mape, 'MAE_event_roads': ev})
    table = pd.DataFrame(rows)
    out_dir = os.path.dirname(args.checkpoint) or '.'
    table.to_csv(os.path.join(out_dir, 'metrics.csv'), index=False)

    print('\nTest windows: %d' % len(real))
    print('\nAverage over all horizons (lower is better):')
    avg = table.groupby(['target', 'method'], sort=False)[['MAE', 'RMSE', 'MAPE_pct', 'MAE_event_roads']].mean()
    print(avg.round(3).to_string())
    print('\nGraphWaveNet by horizon:')
    g = table[table.method == 'GraphWaveNet']
    print(g.pivot(index='horizon_min', columns='target', values='MAE').round(3).to_string())
    if not y_event.any():
        print('\nNote: no events occur in the test period, so event-road error cannot be measured.')

    if args.plotheatmap == "True" and ck['config']['gcn_bool'] and ck['config']['addaptadj']:
        adp = torch.softmax(torch.relu(torch.mm(model.nodevec1, model.nodevec2)), dim=1)
        plt.figure(figsize=(6, 5))
        plt.imshow(adp.detach().cpu().numpy(), cmap='RdYlBu')
        plt.colorbar()
        plt.title('learned adaptive adjacency')
        plt.savefig(os.path.join(out_dir, 'emb.png'), dpi=150)
        plt.close()

    # road with the most variable speed: actual vs predicted, first step ahead
    s = meta['targets'].index('speed_kmh')
    n = int(np.nanargmax(np.nanstd(real[:, 0, :, s], axis=0)))
    plt.figure(figsize=(8, 3))
    plt.plot(real[:, 0, n, s], label='actual')
    plt.plot(preds['GraphWaveNet'][:, 0, n, s], label='predicted')
    plt.title('speed km/h, road %s, 1 step ahead' % meta['edge_ids'][n])
    plt.xlabel('test window')
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, 'wave.png'), dpi=150)
    print('\nSaved metrics.csv and plots in', out_dir)


if __name__ == "__main__":
    main()
