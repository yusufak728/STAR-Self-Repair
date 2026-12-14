"""Train EP networks with differential-pair synapses, inject stuck-at faults, and
retrain with or without STAR repair.

Typical workflow (see README.md and scripts/):
  1. train a fault-free model and store the class-wise free-phase means
       python main.py --model CNN_DIFFS ... --save --collect-class-states
  2. inject faults into the trained model and retrain, with STAR (beta_r > 0)
     or without it (beta_r = 0)
       python main.py --load-path <run dir> --pfault 0.1 --fault-seed 42 \
           --use_class_targets --class_targets_path <run dir>/pre_fault_class_states_mean.pt \
           --beta_r 1.0 ...
"""

import argparse
import os
import random
import sys
from datetime import datetime

import numpy as np
import torch

import model_utils
from model_utils import ACTIVATIONS, P_CNN_DIFFS, P_MLP_DIFFS, evaluate, make_pools, my_init, train
from data_utils import NUM_CLASSES, createHyperparametersFile, get_datasets


class TeeStream:
    """Write console output to several streams (terminal and log file)."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return any(getattr(s, 'isatty', lambda: False)() for s in self.streams)


parser = argparse.ArgumentParser(description='STAR: astrocyte-inspired repair for EP-trained memristive networks')

g = parser.add_argument_group('model and data')
g.add_argument('--model', type=str, default='MLP_DIFFS', choices=['MLP_DIFFS', 'CNN_DIFFS'])
g.add_argument('--task', type=str, default='MNIST', choices=['MNIST', 'CIFAR10', 'CIFAR100'])
g.add_argument('--data-root', type=str, default='.', help='folder for the downloaded datasets')
g.add_argument('--archi', nargs='+', type=int, default=[784, 512, 10], help='layer sizes of the MLP')
g.add_argument('--channels', nargs='+', type=int, default=[32, 64], help='conv channels of the CNN')
g.add_argument('--kernels', nargs='+', type=int, default=[5, 5])
g.add_argument('--strides', nargs='+', type=int, default=[1, 1])
g.add_argument('--paddings', nargs='+', type=int, default=[0, 0])
g.add_argument('--pools', type=str, default='mm', help="one letter per conv layer: m(ax), a(vg) or i(dentity)")
g.add_argument('--fc', nargs='+', type=int, default=[10], help='linear layers after the convs')
g.add_argument('--act', type=str, default='mysig', choices=list(ACTIVATIONS))
g.add_argument('--softmax', action='store_true', help='softmax readout outside the dynamical system (CNN)')
g.add_argument('--data-aug', action='store_true', help='random flip and crop for CIFAR')
g.add_argument('--norm-scale', type=float, default=3.0, help='CIFAR inputs are divided by norm_scale * std')
g.add_argument('--scale', type=float, default=None, help='multiply initial branch conductances by this factor')
g.add_argument('--diffs-init-match', action='store_true',
               help='rescale branch init so the effective weight std matches nn.Conv2d / nn.Linear')
g.add_argument('--no-bias', action='store_true', help='disable (and freeze at zero) all biases')
g.add_argument('--diff-bias', action='store_true', help='represent each bias as a (b+, b-) pair')
g.add_argument('--neuron-init', type=str, default='zeros', choices=['zeros', 'rand'],
               help='initial state of the conv neurons')

g = parser.add_argument_group('EP training')
g.add_argument('--alg', type=str, default='EP', choices=['EP'])
g.add_argument('--loss', type=str, default='mse', choices=['mse', 'cel'])
g.add_argument('--optim', type=str, default='sgd', choices=['sgd', 'adam'])
g.add_argument('--lrs', nargs='+', type=float, default=[], help='one learning rate per synapse')
g.add_argument('--wds', nargs='+', type=float, default=None, help='one weight decay per synapse')
g.add_argument('--mmt', type=float, default=0.0, help='SGD momentum')
g.add_argument('--mbs', type=int, default=20, help='minibatch size')
g.add_argument('--T1', type=int, default=20, help='free phase steps')
g.add_argument('--T2', type=int, default=4, help='nudged phase steps')
g.add_argument('--betas', nargs='+', type=float, default=[0.0, 0.01], help='beta_1 beta_2')
g.add_argument('--thirdphase', action='store_true', help='symmetric EP estimate with a -beta phase')
g.add_argument('--random-sign', action='store_true', help='randomly flip the sign of beta_2')
g.add_argument('--epochs', type=int, default=1)
g.add_argument('--lr-decay', action='store_true', help='cosine annealing of the learning rates')
g.add_argument('--lr-decay-tmax', type=int, default=100, help='T_max of the cosine schedule')
g.add_argument('--eval-every', type=int, default=1, help='full evaluation every N epochs (last epoch always)')

g = parser.add_argument_group('runs and checkpoints')
g.add_argument('--todo', type=str, default='train', choices=['train', 'evaluate'])
g.add_argument('--save', action='store_true', help='save checkpoints and plots under results/')
g.add_argument('--log', action='store_true', help='also write the console output to console.log')
g.add_argument('--load-path', type=str, default='', help='run directory of a trained model (loads model.pt)')
g.add_argument('--resume-opt-state', action='store_true',
               help='with --load-path, also restore optimizer, scheduler and history from checkpoint.tar')
g.add_argument('--seed', type=int, default=None)
g.add_argument('--device', type=int, default=0)

g = parser.add_argument_group('stuck-at faults')
g.add_argument('--pfault', type=float, default=0.0, help='probability that a branch device is faulty')
g.add_argument('--fault-seed', type=int, default=None, help='seed for the fault masks')
g.add_argument('--p-high-frac', type=float, default=0.5, help='fraction of faulty devices that are stuck-high')
g.add_argument('--wmin', type=float, default=0.0, help='lower bound for healthy devices')
g.add_argument('--wmax', type=float, default=1.0, help='upper bound for healthy devices; stuck-high = 2 * wmax')
g.add_argument('--wmin-per-layer', nargs='+', type=float, default=None, help='per-layer wmin (overrides --wmin)')
g.add_argument('--wmax-per-layer', nargs='+', type=float, default=None, help='per-layer wmax (overrides --wmax)')

g = parser.add_argument_group('STAR repair')
g.add_argument('--collect-class-states', action='store_true',
               help='after training, store the class-wise free-phase means (the STAR targets)')
g.add_argument('--num-classes', type=int, default=None, help='defaults to the number of classes of --task')
g.add_argument('--states-tag', type=str, default='pre_fault', help='file prefix for the stored targets')
g.add_argument('--use_class_targets', action='store_true', help='enable STAR with class-wise targets')
g.add_argument('--class_targets_path', type=str, default='', help='file written by --collect-class-states')
g.add_argument('--use_out_target', action='store_true', help='also repair the output layer')
g.add_argument('--beta_r', type=float, default=0.0, help='STAR strength on the hidden layers')
g.add_argument('--beta_r_out', type=float, default=0.0, help='STAR strength on the output layer')

args = parser.parse_args()

# ---------------------------------------------------------------------------
# argument checks and global settings
# ---------------------------------------------------------------------------

if not 0.0 <= args.p_high_frac <= 1.0:
    raise ValueError('--p-high-frac must be between 0 and 1')
if not 0.0 <= args.pfault <= 1.0:
    raise ValueError(f'--pfault must be in [0, 1], received {args.pfault}')
if args.wmin < 0.0:
    raise ValueError(f'--wmin must be non-negative, received {args.wmin}')
if args.pfault > 0.0 and args.wmax < args.wmin:
    raise ValueError('--wmax must be >= --wmin')
if args.eval_every <= 0:
    raise ValueError('--eval-every must be >= 1')
if args.num_classes is None:
    args.num_classes = NUM_CLASSES[args.task]

model_utils.DIFFS_INIT_MATCH = args.diffs_init_match
model_utils.P_HIGH_FRAC = args.p_high_frac
command_line = ' '.join(sys.argv)

# ---------------------------------------------------------------------------
# output folder and logging
# ---------------------------------------------------------------------------

path = ''
if args.save:
    stamp = datetime.now()
    if args.load_path == '':
        path = os.path.join('results', args.alg, args.loss, stamp.strftime('%Y-%m-%d'),
                            stamp.strftime('%H-%M-%S') + f'_gpu{args.device}')
    else:
        # retraining runs are stored inside the folder of the model they start from
        path = os.path.join(args.load_path, stamp.strftime(f'retrain_%Y-%m-%d_%H-%M-%S_gpu{args.device}'))
    os.makedirs(path, exist_ok=True)

if args.log:
    log_path = os.path.join(path or os.getcwd(),
                            'console.log' if path else f"console_{datetime.now():%Y-%m-%d_%H-%M-%S}.log")
    _log_handle = open(log_path, 'w', encoding='utf-8')
    sys.stdout = TeeStream(sys.stdout, _log_handle)
    sys.stderr = TeeStream(sys.stderr, _log_handle)

print('\n' + command_line + '\n')
print(f'[FAULT] p_high_frac={args.p_high_frac}')
if path:
    print(f'[INFO] Saving to {path}')

device = torch.device(f'cuda:{args.device}' if torch.cuda.is_available() else 'cpu')

# ---------------------------------------------------------------------------
# seeding
# ---------------------------------------------------------------------------

seed_worker, make_generator = None, None
if args.seed is not None:
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':16:8')
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    try:
        torch.use_deterministic_algorithms(True)
    except (AttributeError, RuntimeError):
        pass

    def seed_worker(worker_id):
        base_seed = args.seed + worker_id
        np.random.seed(base_seed)
        random.seed(base_seed)
        torch.manual_seed(base_seed)

    def make_generator(offset=0):
        gen = torch.Generator()
        gen.manual_seed(args.seed + offset)
        return gen

# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

train_set, test_set = get_datasets(args.task, args.data_aug, args.norm_scale, args.data_root)
if args.task == 'CIFAR10':
    # unused draw, kept so that seeded CIFAR-10 runs see the same numpy random
    # stream (used by --random-sign) as the runs reported in the paper
    np.random.randint(10)

num_workers = 0 if args.task == 'MNIST' else 1
train_kwargs = {'batch_size': args.mbs, 'shuffle': True, 'num_workers': num_workers}
test_kwargs = {'batch_size': 200, 'shuffle': False, 'num_workers': num_workers}
if make_generator is not None:
    train_kwargs.update(worker_init_fn=seed_worker, generator=make_generator(0))
    test_kwargs.update(worker_init_fn=seed_worker, generator=make_generator(1))
train_loader = torch.utils.data.DataLoader(train_set, **train_kwargs)
test_loader = torch.utils.data.DataLoader(test_set, **test_kwargs)

activation = ACTIVATIONS[args.act]
if args.loss == 'mse':
    criterion = torch.nn.MSELoss(reduction='none').to(device)
else:
    criterion = torch.nn.CrossEntropyLoss(reduction='none').to(device)

# ---------------------------------------------------------------------------
# model: build a new one, or load a trained one and inject faults
# ---------------------------------------------------------------------------

fault_kwargs = dict(pfault=args.pfault, wmin=args.wmin, wmax=args.wmax, fault_seed=args.fault_seed,
                    wmin_per_layer=args.wmin_per_layer, wmax_per_layer=args.wmax_per_layer,
                    bias=not args.no_bias, diff_bias=args.diff_bias)

if args.load_path == '':
    if args.model == 'MLP_DIFFS':
        model = P_MLP_DIFFS(args.archi, activation=activation, **fault_kwargs)
    else:
        in_size, in_channels = (28, 1) if args.task == 'MNIST' else (32, 3)
        model = P_CNN_DIFFS(in_size, [in_channels] + args.channels, args.kernels, args.strides,
                            args.fc, make_pools(args.pools), args.paddings, activation=activation,
                            softmax=args.softmax, **fault_kwargs)
    if args.scale is not None:
        model.apply(my_init(args.scale))
        model.enforce_faults(in_place=True)
else:
    model = torch.load(os.path.join(args.load_path, 'model.pt'), map_location=device, weights_only=False)
    model._ensure_compat_attrs()
    if args.diff_bias:
        model.enable_diff_bias_pairs()

    # resample=True draws fresh masks from --fault-seed (the trained model was fault free)
    model.configure_faults(pfault=args.pfault, wmin=args.wmin, wmax=args.wmax,
                           fault_seed=args.fault_seed, wmin_per_layer=args.wmin_per_layer, wmax_per_layer=args.wmax_per_layer,
                           resample=True)
    for i, syn in enumerate(model.synapses):
        high = int(syn.fault_mask_high_wp.sum() + syn.fault_mask_high_wn.sum())
        zero = int(syn.fault_mask_zero_wp.sum() + syn.fault_mask_zero_wn.sum())
        print(f'[FAULT] layer {i}: stuck-high={high} SA-0={zero}')

model.diffs_init_match = args.diffs_init_match
model.neuron_init = args.neuron_init

if args.no_bias:
    for module in model.modules():
        for name in ('bias', 'Bp_raw', 'Bn_raw'):
            p = getattr(module, name, None)
            if isinstance(p, torch.nn.Parameter):
                with torch.no_grad():
                    p.zero_()
                p.requires_grad_(False)

model.to(device)
print(model)

# ---------------------------------------------------------------------------
# STAR targets
# ---------------------------------------------------------------------------

targets_h_class, target_out_class = None, None
N_hidden = 1.0
star_on = args.beta_r != 0.0 or (args.use_out_target and args.beta_r_out != 0.0)

if star_on:
    if not (args.use_class_targets and args.class_targets_path):
        raise ValueError('STAR needs --use_class_targets and --class_targets_path')
    payload = torch.load(args.class_targets_path, map_location=device)
    means_by_class = [t.to(device) for t in payload['means_by_class']]
    if args.use_out_target:
        targets_h_class, target_out_class = means_by_class[:-1], means_by_class[-1]
    else:
        targets_h_class = means_by_class
    # N_hidden normalizes R_h; it equals the number of hidden neurons when
    # --num-classes matches the number of rows in the targets file
    total_hidden = sum(t.size(0) * t.size(1) / args.num_classes for t in targets_h_class)
    N_hidden = float(total_hidden) if total_hidden > 0 else 1.0
    print(f'[STAR] {len(targets_h_class)} hidden target layers, output target: '
          f'{"yes" if target_out_class is not None else "no"}, '
          f'beta_r={args.beta_r}, beta_r_out={args.beta_r_out}')

betas = args.betas[0], args.betas[1]

# ---------------------------------------------------------------------------
# train / evaluate
# ---------------------------------------------------------------------------

if args.todo == 'train':
    if len(args.lrs) != len(model.synapses):
        raise ValueError(f'--lrs needs {len(model.synapses)} values, got {len(args.lrs)}')

    optim_params = []
    for idx, syn in enumerate(model.synapses):
        group = {'params': syn.parameters(), 'lr': args.lrs[idx]}
        if args.wds is not None:
            group['weight_decay'] = args.wds[idx]
        optim_params.append(group)

    if args.optim == 'sgd':
        optimizer = torch.optim.SGD(optim_params, momentum=args.mmt)
    else:
        optimizer = torch.optim.Adam(optim_params)

    scheduler = None
    if args.lr_decay:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.lr_decay_tmax, eta_min=1e-5)
        if args.lr_decay_tmax < args.epochs:
            print(f'[WARN] epochs ({args.epochs}) > T_max ({args.lr_decay_tmax}): '
                  f'the learning rate stays at eta_min after epoch {args.lr_decay_tmax}')

    checkpoint = None
    if args.load_path != '' and args.resume_opt_state:
        checkpoint = torch.load(os.path.join(args.load_path, 'checkpoint.tar'), weights_only=False)
        optimizer.load_state_dict(checkpoint['opt'])
        if checkpoint['scheduler'] is not None and scheduler is not None:
            scheduler.load_state_dict(checkpoint['scheduler'])
            scheduler.T_max = args.lr_decay_tmax

    print(optimizer)
    if args.save:
        createHyperparametersFile(path, args, model, command_line)

    train(model, optimizer, train_loader, test_loader, args.T1, args.T2, betas, device, args.epochs,
          criterion, random_sign=args.random_sign, save=args.save, path=path, checkpoint=checkpoint,
          thirdphase=args.thirdphase, scheduler=scheduler,
          collect_class_states=args.collect_class_states, num_classes=args.num_classes,
          states_tag=args.states_tag, beta_r_h=args.beta_r, beta_r_out=args.beta_r_out,
          N_hidden=N_hidden, repair_targets_h_class=targets_h_class,
          repair_target_out_class=target_out_class, eval_every=args.eval_every)

elif args.todo == 'evaluate':
    train_acc = evaluate(model, train_loader, args.T1, device) / len(train_set)
    test_acc = evaluate(model, test_loader, args.T1, device) / len(test_set)
    if path:
        with open(os.path.join(path, 'hyperparameters.txt'), 'a') as f:
            print(f'\nTrain accuracy : {train_acc:.4f}\nTest accuracy : {test_acc:.4f}', file=f)
