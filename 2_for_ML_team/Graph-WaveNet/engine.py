import torch.optim as optim
from model import *
import util


def build_model(config, num_nodes, supports, device, aptinit=None):
    """Graph WaveNet with one output channel per (horizon step, target)."""
    if config['aptonly']:
        supports = None
    model = gwnet(device, num_nodes, config['dropout'], supports=None if supports is None else list(supports),
                  gcn_bool=config['gcn_bool'], addaptadj=config['addaptadj'], aptinit=aptinit,
                  in_dim=config['in_dim'], out_dim=config['seq_length'] * config['num_targets'],
                  residual_channels=config['nhid'], dilation_channels=config['nhid'],
                  skip_channels=config['nhid'] * 8, end_channels=config['nhid'] * 16,
                  blocks=config['blocks'], layers=config['layers'])
    # The model must reduce the time axis to exactly 1 (history + 1 padded step).
    if model.receptive_field < config['seq_length_x'] + 1:
        raise ValueError('receptive field %d is shorter than history+1 = %d; increase --blocks'
                         % (model.receptive_field, config['seq_length_x'] + 1))
    return model.to(device)


def forward(model, x, seq_length, num_targets):
    """x: [B, T, N, F] standardised -> [B, seq_length, N, num_targets] standardised."""
    inp = x.transpose(1, 3)                      # [B, F, N, T]
    inp = nn.functional.pad(inp, (1, 0, 0, 0))   # as in the original Graph-WaveNet engine
    out = model(inp)                             # [B, seq_length*num_targets, N, 1]
    b, _, n, _ = out.shape
    return out.reshape(b, seq_length, num_targets, n).permute(0, 1, 3, 2)


class trainer():
    def __init__(self, model, y_scaler, lrate, wdecay, device, seq_length, num_targets):
        self.model = model
        self.optimizer = optim.Adam(self.model.parameters(), lr=lrate, weight_decay=wdecay)
        self.mean = torch.tensor(y_scaler.mean, dtype=torch.float32, device=device)
        self.std = torch.tensor(y_scaler.std, dtype=torch.float32, device=device)
        self.seq_length = seq_length
        self.num_targets = num_targets
        self.clip = 5

    def _loss(self, input, real_val):
        """
        Masked MAE in standardised units, so speed, flow, density and congestion
        carry equal weight. Only missing (NaN) readings are masked. The original
        code masks zeros, which here are real values (empty road, standstill).
        """
        output = forward(self.model, input, self.seq_length, self.num_targets)
        real = (real_val - self.mean) / self.std
        mask = ~torch.isnan(real)
        real = torch.where(mask, real, output.detach())
        return (output - real).abs().sum() / mask.sum().clamp(min=1)

    def train(self, input, real_val):
        self.model.train()
        self.optimizer.zero_grad()
        loss = self._loss(input, real_val)
        loss.backward()
        if self.clip is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.clip)
        self.optimizer.step()
        return loss.item()

    def eval(self, input, real_val):
        self.model.eval()
        with torch.no_grad():
            return self._loss(input, real_val).item()
