import torch
import numpy as np
import argparse
import os
import random
import time
import util
from engine import trainer, build_model

parser = argparse.ArgumentParser()
parser.add_argument('--device',type=str,default='auto',help='auto, cpu, cuda:0, ...')
parser.add_argument('--data',type=str,default='data/IITD-1min',help='data path')
parser.add_argument('--adjdata',type=str,default=None,help='adj data path (default: <data>/adj_mx.pkl)')
parser.add_argument('--adjtype',type=str,default='doubletransition',help='adj type')
parser.add_argument('--gcn_bool',action='store_true',help='whether to add graph convolution layer')
parser.add_argument('--aptonly',action='store_true',help='whether only adaptive adj')
parser.add_argument('--addaptadj',action='store_true',help='whether add adaptive adj')
parser.add_argument('--randomadj',action='store_true',help='whether random initialize adaptive adj')
parser.add_argument('--nhid',type=int,default=32,help='')
parser.add_argument('--blocks',type=int,default=5,help='5 blocks x 2 layers gives receptive field 16')
parser.add_argument('--layers',type=int,default=2,help='')
parser.add_argument('--batch_size',type=int,default=16,help='batch size')
parser.add_argument('--learning_rate',type=float,default=0.001,help='learning rate')
parser.add_argument('--dropout',type=float,default=0.3,help='dropout rate')
parser.add_argument('--weight_decay',type=float,default=0.0001,help='weight decay rate')
parser.add_argument('--epochs',type=int,default=100,help='')
parser.add_argument('--patience',type=int,default=20,help='stop after this many epochs without improvement')
parser.add_argument('--print_every',type=int,default=50,help='')
parser.add_argument('--seed',type=int,default=99,help='random seed')
parser.add_argument('--save',type=str,default='./garage/iitd',help='save folder')


def main():
    args = parser.parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if args.device == 'auto':
        args.device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    device = torch.device(args.device)

    #load data
    dataloader = util.load_dataset(args.data, args.batch_size, args.batch_size, args.batch_size)
    meta = dataloader['meta']
    adjdata = args.adjdata or os.path.join(args.data, 'adj_mx.pkl')
    _, _, adj_mx = util.load_adj(adjdata, args.adjtype)
    supports = [torch.tensor(np.array(i), dtype=torch.float32).to(device) for i in adj_mx]
    num_nodes = len(meta['edge_ids'])

    config = vars(args).copy()
    config.update(in_dim=len(meta['features']), num_targets=len(meta['targets']),
                  seq_length=meta['seq_length_y'], seq_length_x=meta['seq_length_x'])
    print(config)

    adjinit = None if args.randomadj else supports[0]
    model = build_model(config, num_nodes, supports, device, aptinit=adjinit)
    engine = trainer(model, dataloader['y_scaler'], args.learning_rate, args.weight_decay, device,
                     config['seq_length'], config['num_targets'])
    print('parameters:', sum(p.numel() for p in model.parameters()),
          '| train windows:', len(dataloader['x_train']),
          '| val windows:', len(dataloader['x_val']))
    if meta['num_runs'] < 3:
        print('WARNING: only %d simulation run(s). This checks the pipeline; it cannot '
              'produce a model that generalises.' % meta['num_runs'])

    os.makedirs(args.save, exist_ok=True)
    best_path = os.path.join(args.save, 'best.pth')
    x_val = torch.tensor(dataloader['x_val'])
    y_val = torch.tensor(dataloader['y_val'])

    print("start training...",flush=True)
    best, best_epoch, train_time = float('inf'), 0, []
    for i in range(1,args.epochs+1):
        train_loss = []
        t1 = time.time()
        dataloader['train_loader'].shuffle()
        for iter, (x, y) in enumerate(dataloader['train_loader'].get_iterator()):
            loss = engine.train(torch.tensor(x).to(device), torch.tensor(y).to(device))
            train_loss.append(loss)
        train_time.append(time.time()-t1)

        #validation over the whole set at once
        losses, sizes = [], []
        for s in range(0, len(x_val), args.batch_size):
            xb, yb = x_val[s:s + args.batch_size].to(device), y_val[s:s + args.batch_size].to(device)
            losses.append(engine.eval(xb, yb))
            sizes.append(len(xb))
        valid_loss = float(np.average(losses, weights=sizes))

        log = 'Epoch: {:03d}, Train Loss: {:.4f}, Valid Loss: {:.4f}, {:.1f} s'
        print(log.format(i, np.mean(train_loss), valid_loss, train_time[-1]),flush=True)

        if valid_loss < best:
            best, best_epoch = valid_loss, i
            torch.save({'state_dict': engine.model.state_dict(), 'config': config, 'meta': meta,
                        'supports': [s.cpu() for s in supports],
                        'x_mean': dataloader['scaler'].mean.tolist(),
                        'x_std': dataloader['scaler'].std.tolist()}, best_path)
        elif i - best_epoch >= args.patience:
            print('Early stopping at epoch', i)
            break

    print("Average Training Time: {:.4f} secs/epoch".format(np.mean(train_time)))
    print("Best valid loss {:.4f} at epoch {}. Saved {}".format(best, best_epoch, best_path))
    print("Now run: python test.py --data {} --checkpoint {}".format(args.data, best_path))


if __name__ == "__main__":
    t1 = time.time()
    main()
    t2 = time.time()
    print("Total time spent: {:.4f}".format(t2-t1))
