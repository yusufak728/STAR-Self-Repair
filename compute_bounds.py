"""Print per-layer conductance bounds for a trained model.

wmax of each layer is a percentile of the pooled branch values {W+, W-} of that
layer, and wmin = wmax / on_off_ratio (100 in the paper). The output can be pasted
into --wmin-per-layer / --wmax-per-layer.

    python compute_bounds.py --load-path results/EP/cel/<date>/<run> --percentiles 99 99 99.9 99.9 99
"""

import argparse
import os

import torch


parser = argparse.ArgumentParser()
parser.add_argument('--load-path', required=True, help='run directory containing model.pt')
parser.add_argument('--percentiles', nargs='+', type=float, required=True,
                    help='one percentile per synapse, or a single value for all layers')
parser.add_argument('--on-off-ratio', type=float, default=100.0)
args = parser.parse_args()

model = torch.load(os.path.join(args.load_path, 'model.pt'), map_location='cpu', weights_only=False)
n = len(model.synapses)
pcts = args.percentiles * n if len(args.percentiles) == 1 else args.percentiles
if len(pcts) != n:
    raise ValueError(f'need 1 or {n} percentiles, got {len(pcts)}')

wmins, wmaxs = [], []
with torch.no_grad():
    for i, (syn, p) in enumerate(zip(model.synapses, pcts)):
        branches = torch.cat([syn.Wp.flatten(), syn.Wn.flatten()]).double()
        wmax = torch.quantile(branches, p / 100.0).item() if branches.numel() <= 2 ** 24 \
            else torch.kthvalue(branches, max(1, int(round(p / 100.0 * branches.numel())))).values.item()
        wmins.append(wmax / args.on_off_ratio)
        wmaxs.append(wmax)
        print(f'layer {i}: {p}th percentile, wmax = {wmax:.6g}, wmin = {wmax / args.on_off_ratio:.6g}')

print('\n--wmin-per-layer ' + ' '.join(f'{w:.6g}' for w in wmins))
print('--wmax-per-layer ' + ' '.join(f'{w:.6g}' for w in wmaxs))
