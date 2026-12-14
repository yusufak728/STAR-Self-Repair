"""Models, fault model, hardware non-idealities and the EP training loop for STAR.

The networks are convergent recurrent networks trained with Equilibrium
Propagation (EP). Every synapse is a differential pair W = W+ - W-, where each
branch is a non-negative conductance. Stuck-at faults are injected per branch
device, and STAR adds a repair nudge toward stored pre-fault activation targets
during the nudged phase(s) of EP.
"""

import math
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data_utils import plot_acc, timeSince


# ---------------------------------------------------------------------------
# Module-level settings, filled in by main.py from the command line
# ---------------------------------------------------------------------------

DIFFS_INIT_MATCH = False   # rescale branch init so std(W+ - W-) matches nn.Linear / nn.Conv2d
P_HIGH_FRAC = 0.5          # fraction of faulty devices that are stuck-high (rest are SA-0)


# ---------------------------------------------------------------------------
# Activations
# ---------------------------------------------------------------------------

def my_sigmoid(x):
    """Steepened sigmoid, 1 / (1 + exp(-4(x - 0.5)))."""
    return 1 / (1 + torch.exp(-4 * (x - 0.5)))


def hard_sigmoid(x):
    """(1 + hardtanh(2x - 1)) / 2, active band [0, 1]."""
    return (1 + F.hardtanh(2 * x - 1)) * 0.5


def my_hard_sig(x):
    """(1 + hardtanh(x - 1)) / 2, active band [0, 2]."""
    return (1 + F.hardtanh(x - 1)) * 0.5


ACTIVATIONS = {'mysig': my_sigmoid, 'hard_sigmoid': hard_sigmoid, 'my_hard_sig': my_hard_sig}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def copy(neurons):
    return [torch.empty_like(n).copy_(n.data).requires_grad_() for n in neurons]


def make_pools(letters):
    pools = []
    for p in letters:
        if p == 'm':
            pools.append(nn.MaxPool2d(2, stride=2))
        elif p == 'a':
            pools.append(nn.AvgPool2d(2, stride=2))
        elif p == 'i':
            pools.append(nn.Identity())
    return pools


def my_init(scale):
    """Rescale the branch conductances (and biases) of every differential layer."""
    def my_scaled_init(m):
        if isinstance(m, (SimpleDiffConv2d, SimpleDiffLinear)):
            with torch.no_grad():
                m.Wp_raw.data.mul_(scale).clamp_(min=0.0)
                m.Wn_raw.data.mul_(scale).clamp_(min=0.0)
                if m.bias is not None:
                    m.bias.data.mul_(scale)
                if m.Bp_raw is not None and m.Bn_raw is not None:
                    m.Bp_raw.data.mul_(scale).clamp_(min=0.0)
                    m.Bn_raw.data.mul_(scale).clamp_(min=0.0)
    return my_scaled_init


@torch.no_grad()
def _accumulate(sums, onehot, neurons, batch_size):
    for idx, n in enumerate(neurons):
        sums[idx] += onehot.t() @ n.view(batch_size, -1)


def collect_free_phase_class_means(model, loader, T1, device, num_classes):
    """Run the free phase (beta = 0) for T1 steps on every training sample and
    return the per-class mean equilibrium state of each neuron layer. These are
    the STAR activation targets mu_y^n.

    Returns (means_by_class, counts, n_samples), where means_by_class[l] has
    shape [num_classes, D_l] with D_l the flattened size of layer l."""
    was_training = model.training
    model.eval()
    mse = nn.MSELoss(reduction='none').to(device)
    sums, n_samples = None, 0
    counts = torch.zeros(num_classes, dtype=torch.long, device=device)

    for x, y in loader:
        x, y = x.to(device), y.to(device)
        neurons = model.init_neurons(x.size(0), device)
        neurons = model(x, y, neurons, T1, beta=0.0, criterion=mse)
        if sums is None:
            sums = [torch.zeros(num_classes, n[0].numel(), device=device) for n in neurons]
        onehot = F.one_hot(y, num_classes=num_classes).float()
        _accumulate(sums, onehot, neurons, x.size(0))
        counts += onehot.sum(dim=0).long()
        n_samples += x.size(0)

    denom = counts.clamp_min(1).view(-1, 1)
    means_by_class = [s / denom for s in sums] if sums is not None else []
    if was_training:
        model.train()
    return means_by_class, counts, n_samples


# ---------------------------------------------------------------------------
# Differential-pair layers with stuck-at faults
# ---------------------------------------------------------------------------

class _FaultyDiffPair:
    """Fault model shared by SimpleDiffLinear and SimpleDiffConv2d.

    Each branch device is independently faulty with probability pfault. A faulty
    device is stuck-high (2 * wmax) with probability P_HIGH_FRAC and stuck at
    zero otherwise. Healthy devices are clamped to [wmin, wmax] when pfault > 0."""

    def _init_fault_buffers(self):
        for name in ('fault_mask_zero_wp', 'fault_mask_high_wp'):
            if not hasattr(self, name):
                self.register_buffer(name, torch.zeros_like(self.Wp_raw, dtype=torch.bool))
        for name in ('fault_mask_zero_wn', 'fault_mask_high_wn'):
            if not hasattr(self, name):
                self.register_buffer(name, torch.zeros_like(self.Wn_raw, dtype=torch.bool))
        defaults = {'_faults_initialized': False, '_fault_pf': 0.0, '_fault_wmin': 0.0,
                    '_fault_wmax': 0.0, '_fault_stuck_high': 0.0}
        for name, value in defaults.items():
            if not hasattr(self, name):
                self.register_buffer(name, torch.tensor(value))

    def initialize_faults(self, pfault, wmin, wmax, stuck_high_value, resample=False, seed=None):
        self._init_fault_buffers()
        if pfault > 0.0 and wmax < wmin:
            raise ValueError(f"wmax ({wmax}) must be >= wmin ({wmin})")
        if not 0.0 <= pfault <= 1.0:
            raise ValueError(f"pfault must be in [0, 1], received {pfault}")

        should_sample = resample or not bool(self._faults_initialized.item())
        self._fault_pf.fill_(pfault)
        self._fault_wmin.fill_(wmin)
        self._fault_wmax.fill_(wmax)
        self._fault_stuck_high.fill_(stuck_high_value)

        if should_sample:
            masks = (self.fault_mask_zero_wp, self.fault_mask_high_wp,
                     self.fault_mask_zero_wn, self.fault_mask_high_wn)
            if pfault <= 0.0:
                for m in masks:
                    m.zero_()
            else:
                seed_wn = None if seed is None else seed + 1
                self._sample_fault_masks(self.Wp_raw, self.fault_mask_zero_wp,
                                         self.fault_mask_high_wp, pfault, seed)
                self._sample_fault_masks(self.Wn_raw, self.fault_mask_zero_wn,
                                         self.fault_mask_high_wn, pfault, seed_wn)
            self._faults_initialized.fill_(True)
        self.apply_fault_constraints()

    @staticmethod
    def _sample_fault_masks(weight, zero_mask, high_mask, pfault, seed=None):
        if seed is None:
            faults = torch.rand_like(weight) < pfault
            high = torch.rand_like(weight) < P_HIGH_FRAC
        else:
            gen = torch.Generator(device=weight.device)
            gen.manual_seed(int(seed))
            faults = torch.rand(weight.shape, generator=gen, device=weight.device) < pfault
            high = torch.rand(weight.shape, generator=gen, device=weight.device) < P_HIGH_FRAC
        high_mask.copy_(faults & high)
        zero_mask.copy_(faults & ~high)

    def apply_fault_constraints(self, in_place=True):
        """Write the faulted / clamped branch values back into the raw parameters.
        Called after every optimizer step, so faulty devices never move."""
        self._init_fault_buffers()
        if not bool(self._faults_initialized.item()):
            return
        if not in_place:
            return self._effective_branches()
        with torch.no_grad():
            Wp_eff, Wn_eff = self._effective_branches()
            self.Wp_raw.copy_(Wp_eff)
            self.Wn_raw.copy_(Wn_eff)

    def _apply_faults(self, W, mask_high, mask_zero, stuck_high, sa0_value, wmin, wmax, should_clamp):
        if mask_high.any():
            W = torch.where(mask_high, stuck_high, W)
        if mask_zero.any():
            W = torch.where(mask_zero, sa0_value, W)
        if should_clamp:
            healthy = ~mask_high & ~mask_zero
            if healthy.any():
                W = torch.where(healthy, torch.clamp(W, min=wmin, max=wmax), W)
        return W

    def _effective_branches(self):
        self._init_fault_buffers()
        Wp = torch.clamp(self.Wp_raw, min=0.0)
        Wn = torch.clamp(self.Wn_raw, min=0.0)
        if not bool(self._faults_initialized.item()):
            return Wp, Wn

        dev, dt = Wp.device, Wp.dtype
        wmin = float(self._fault_wmin.item())
        wmax = float(self._fault_wmax.item())
        stuck_high = torch.tensor(float(self._fault_stuck_high.item()), device=dev, dtype=dt)
        sa0_value = torch.tensor(0.0, device=dev, dtype=dt)
        should_clamp = float(self._fault_pf.item()) > 0.0

        Wp = self._apply_faults(Wp, self.fault_mask_high_wp, self.fault_mask_zero_wp,
                                stuck_high, sa0_value, wmin, wmax, should_clamp)
        Wn = self._apply_faults(Wn, self.fault_mask_high_wn, self.fault_mask_zero_wn,
                                stuck_high, sa0_value, wmin, wmax, should_clamp)
        return Wp, Wn

    def effective_bias(self):
        if self.Bp_raw is not None and self.Bn_raw is not None:
            return torch.clamp(self.Bp_raw, min=0.0) - torch.clamp(self.Bn_raw, min=0.0)
        return self.bias

    def enable_diff_bias_pair(self):
        """Convert a single bias into a (b+, b-) pair, e.g. for a loaded checkpoint."""
        self.diff_bias = True
        if self.Bp_raw is not None and self.Bn_raw is not None:
            return
        if self.bias is None:
            self.register_parameter('bias', None)
            return
        with torch.no_grad():
            b = self.bias.detach()
            self.Bp_raw = nn.Parameter(torch.clamp(b, min=0.0).clone())
            self.Bn_raw = nn.Parameter(torch.clamp(-b, min=0.0).clone())
        self.register_parameter('bias', None)

    @property
    def Wp(self):
        return self._effective_branches()[0]

    @property
    def Wn(self):
        return self._effective_branches()[1]

    @property
    def weight(self):
        Wp, Wn = self._effective_branches()
        return Wp - Wn

    def _init_bias(self, out_features, bias, diff_bias):
        self.Bp_raw = None
        self.Bn_raw = None
        if bias and diff_bias:
            self.register_parameter('bias', None)
            self.Bp_raw = nn.Parameter(torch.empty(out_features))
            self.Bn_raw = nn.Parameter(torch.empty(out_features))
        elif bias:
            self.bias = nn.Parameter(torch.empty(out_features))
        else:
            self.register_parameter('bias', None)

    def _reset_bias(self, bound):
        if self.bias is not None:
            nn.init.uniform_(self.bias, -bound, bound)
        if self.Bp_raw is not None and self.Bn_raw is not None:
            base = torch.empty_like(self.Bp_raw)
            nn.init.uniform_(base, -bound, bound)
            self.Bp_raw.copy_(torch.clamp(base, min=0.0))
            self.Bn_raw.copy_(torch.clamp(-base, min=0.0))


class SimpleDiffLinear(_FaultyDiffPair, nn.Module):
    """Linear layer with W = W+ - W-, both branches non-negative."""

    def __init__(self, in_features, out_features, bias=True, diff_bias=False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.diff_bias = bool(diff_bias)
        self.Wp_raw = nn.Parameter(torch.empty(out_features, in_features))
        self.Wn_raw = nn.Parameter(torch.empty(out_features, in_features))
        self._init_bias(out_features, bias, self.diff_bias)
        self.reset_parameters()
        self._init_fault_buffers()

    def reset_parameters(self):
        fan_in = self.in_features
        # each branch ~ U(0, span): Var[W+ - W-] = span^2 / 6
        span = math.sqrt(2.0 / fan_in) if DIFFS_INIT_MATCH else math.sqrt(12.0 / fan_in)
        with torch.no_grad():
            self.Wp_raw.uniform_(0.0, span)
            self.Wn_raw.uniform_(0.0, span)
            self._reset_bias(1 / math.sqrt(fan_in))

    def branch_currents(self, x):
        Wp, Wn = self._effective_branches()
        return F.linear(x, Wp), F.linear(x, Wn)

    def forward(self, x):
        pos, neg = self.branch_currents(x)
        out = pos - neg
        bias = self.effective_bias()
        return out if bias is None else out + bias


class SimpleDiffConv2d(_FaultyDiffPair, nn.Module):
    """2D convolution with W = W+ - W-, both branches non-negative."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0,
                 dilation=1, groups=1, bias=True, diff_bias=False):
        super().__init__()
        pair = lambda v: (v, v) if isinstance(v, int) else v
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = pair(kernel_size)
        self.stride = pair(stride)
        self.padding = pair(padding)
        self.dilation = pair(dilation)
        self.groups = groups
        self.diff_bias = bool(diff_bias)

        shape = (out_channels, in_channels // groups, *self.kernel_size)
        self.Wp_raw = nn.Parameter(torch.empty(shape))
        self.Wn_raw = nn.Parameter(torch.empty(shape))
        self._init_bias(out_channels, bias, self.diff_bias)
        self.reset_parameters()
        self._init_fault_buffers()

    def reset_parameters(self):
        fan_in = (self.in_channels // self.groups) * self.kernel_size[0] * self.kernel_size[1]
        with torch.no_grad():
            nn.init.kaiming_uniform_(self.Wp_raw, math.sqrt(5))
            nn.init.kaiming_uniform_(self.Wn_raw, math.sqrt(5))
            self.Wp_raw.clamp_(min=0.0)
            self.Wn_raw.clamp_(min=0.0)
            if DIFFS_INIT_MATCH:
                # clamped-uniform branches give Var[W+ - W-] = 5b^2/24 instead of the
                # standard b^2/3; sqrt(8/5) restores the standard effective-weight std
                c = math.sqrt(8.0 / 5.0)
                self.Wp_raw.mul_(c)
                self.Wn_raw.mul_(c)
            self._reset_bias(1.0 / math.sqrt(fan_in))

    def branch_currents(self, x):
        Wp, Wn = self._effective_branches()
        conv = lambda w: F.conv2d(x, w, None, self.stride, self.padding, self.dilation, self.groups)
        return conv(Wp), conv(Wn)

    def forward(self, x):
        pos, neg = self.branch_currents(x)
        out = pos - neg
        bias = self.effective_bias()
        return out if bias is None else out + bias.view(1, -1, 1, 1)


# ---------------------------------------------------------------------------
# EP networks
# ---------------------------------------------------------------------------

class _EPNetwork(nn.Module):
    """Fault configuration and the EP weight update, shared by both networks."""

    def configure_faults(self, pfault=None, wmin=None, wmax=None, fault_seed=None,
                         wmin_per_layer=None, wmax_per_layer=None, resample=False):
        """Sample (or re-apply) stuck-at faults on every synapse. Layer l uses fault
        seed fault_seed + l for W+ and fault_seed + l + 1 for W-."""
        self._ensure_compat_attrs()
        for name, value in (('pfault', pfault), ('wmin', wmin), ('wmax', wmax),
                            ('fault_seed', fault_seed), ('wmin_per_layer', wmin_per_layer), ('wmax_per_layer', wmax_per_layer)):
            if value is not None:
                setattr(self, name, value)
        self._stuck_high_value = 2.0 * self.wmax

        n = len(self.synapses)
        for name in ('wmin_per_layer', 'wmax_per_layer'):
            values = getattr(self, name)
            if values is not None and len(values) != n:
                raise ValueError(f"{name} must have length {n}, got {len(values)}")

        seed = self.fault_seed
        for idx, layer in enumerate(self.synapses):
            layer_wmin = self.wmin_per_layer[idx] if self.wmin_per_layer is not None else self.wmin
            layer_wmax = self.wmax_per_layer[idx] if self.wmax_per_layer is not None else self.wmax
            layer.initialize_faults(self.pfault, layer_wmin, layer_wmax, 2.0 * layer_wmax,
                                    resample=resample, seed=None if seed is None else int(seed) + idx)
        self._faults_configured = True
        print(f"[FAULT] {self.__class__.__name__}: pfault={self.pfault:.3f} "
              f"p_high_frac={P_HIGH_FRAC} fault_seed={self.fault_seed}")

    def enforce_faults(self, in_place=True):
        if not getattr(self, '_faults_configured', False):
            return
        for layer in self.synapses:
            layer.apply_fault_constraints(in_place=in_place)

    def enable_diff_bias_pairs(self):
        self.diff_bias = True
        for layer in self.synapses:
            layer.enable_diff_bias_pair()

    def compute_syn_grads(self, x, y, neurons_1, neurons_2, betas, criterion):
        """EP update: p.grad = -(dPhi/dp(s_2) - dPhi/dp(s_1)) / (beta_2 - beta_1)."""
        beta_1, beta_2 = betas
        self.zero_grad()
        phi_1 = self.Phi(x, y, neurons_1, beta_1, criterion).mean()
        phi_2 = self.Phi(x, y, neurons_2, beta_2, criterion).mean()
        delta_phi = (phi_2 - phi_1) / (beta_1 - beta_2)
        delta_phi.backward()

    @staticmethod
    def _subtract_star(phi, neurons, labels, beta_r_h, beta_r_out, N_hidden,
                       targets_h_class, target_out_class):
        """Subtract the STAR repair energy from Phi:
        beta_r * R_h with R_h = sum_n 0.5 ||s_n - mu_y^n||^2 / N_hidden, and
        beta_r_out * R_out with R_out = 0.5 ||s_out - mu_y^out||^2."""
        B = labels.size(0)
        if beta_r_h != 0.0 and targets_h_class is not None:
            rep_h = 0.0
            for li, T_l in enumerate(targets_h_class):
                cur = neurons[li]
                tgt = T_l.index_select(0, labels).view(B, *cur.shape[1:])
                rep_h += 0.5 * ((cur - tgt) ** 2).view(B, -1).sum(dim=1)
            rep_h = rep_h / float(N_hidden)
            phi -= beta_r_h * rep_h
        if beta_r_out != 0.0 and target_out_class is not None:
            cur = neurons[-1]
            tgt = target_out_class.index_select(0, labels).view(B, *cur.shape[1:])
            rep_o = 0.5 * ((cur - tgt) ** 2).view(B, -1).sum(dim=1)
            phi -= beta_r_out * rep_o
        return phi

    def forward(self, x, y, neurons, T, beta=0.0, criterion=nn.MSELoss(reduction='none'),
                beta_r_h=0.0, beta_r_out=0.0, N_hidden=1.0,
                repair_targets_h_class=None, repair_target_out_class=None):
        """Run T steps of the dynamics s <- sigma(dPhi/ds)."""
        not_mse = criterion.__class__.__name__.find('MSE') == -1
        mbs = x.size(0)
        for _ in range(T):
            phi = self.Phi(x, y, neurons, beta, criterion, beta_r_h=beta_r_h,
                           beta_r_out=beta_r_out, N_hidden=N_hidden,
                           repair_targets_h_class=repair_targets_h_class,
                           repair_target_out_class=repair_target_out_class)
            init_grads = torch.ones(mbs, dtype=torch.float, device=x.device, requires_grad=True)
            grads = torch.autograd.grad(phi, neurons, grad_outputs=init_grads)
            for idx in range(len(neurons) - 1):
                neurons[idx] = self.activation(grads[idx])
                neurons[idx].requires_grad = True
            if not_mse and not self.softmax:
                neurons[-1] = grads[-1]
            else:
                neurons[-1] = self.activation(grads[-1])
            neurons[-1].requires_grad = True
        return neurons

    def _ensure_compat_attrs(self):
        """Fill in attributes missing from checkpoints saved by older code."""
        defaults = {'pfault': 0.0, 'wmin': 0.0, 'wmax': 1.0, 'wmin_per_layer': None,
                    'wmax_per_layer': None, 'diff_bias': False, 'fault_seed': None,
                    '_faults_configured': False, 'supports_repair': True}
        for name, value in defaults.items():
            if not hasattr(self, name):
                setattr(self, name, value)
        if not hasattr(self, '_stuck_high_value'):
            self._stuck_high_value = 2.0 * self.wmax


class P_MLP_DIFFS(_EPNetwork):
    """Fully connected EP network (MLP-1H / MLP-2H) with differential-pair synapses."""

    def __init__(self, archi, activation=my_sigmoid, pfault=0.0, wmin=0.0, wmax=1.0,
                 fault_seed=None, wmin_per_layer=None, wmax_per_layer=None,
                 bias=True, diff_bias=False):
        super().__init__()
        self.activation = activation
        self.archi = archi
        self.softmax = False
        self.nc = archi[-1]
        self.pfault, self.wmin, self.wmax = pfault, wmin, wmax
        self.wmin_per_layer, self.wmax_per_layer = wmin_per_layer, wmax_per_layer
        self.diff_bias = diff_bias
        self.fault_seed = fault_seed
        self._stuck_high_value = 2.0 * wmax
        self._faults_configured = False
        self.supports_repair = True

        self.synapses = nn.ModuleList(
            SimpleDiffLinear(archi[i], archi[i + 1], bias=bias, diff_bias=diff_bias)
            for i in range(len(archi) - 1))
        self.configure_faults(resample=True)

    def Phi(self, x, y, neurons, beta, criterion, beta_r_h=0.0, beta_r_out=0.0,
            N_hidden=1.0, repair_targets_h_class=None, repair_target_out_class=None):
        """Primitive function Phi = sum_n s_n . (W_n s_{n-1} + b_n) - beta * L - STAR terms."""
        x = x.view(x.size(0), -1)
        layers = [x] + neurons
        phi = 0.0
        for idx, synapse in enumerate(self.synapses):
            phi += torch.sum(synapse(layers[idx]) * layers[idx + 1], dim=1)

        labels = y.view(-1).long()
        if beta != 0.0:
            if criterion.__class__.__name__.find('MSE') != -1:
                y_onehot = F.one_hot(labels, num_classes=self.nc)
                L = 0.5 * criterion(layers[-1].float(), y_onehot.float()).sum(dim=1)
            else:
                L = criterion(layers[-1].float(), labels)
            phi -= beta * L

        return self._subtract_star(phi, neurons, labels, beta_r_h, beta_r_out, N_hidden,
                                   repair_targets_h_class, repair_target_out_class)

    def init_neurons(self, mbs, device):
        return [torch.zeros((mbs, size), requires_grad=True, device=device)
                for size in self.archi[1:]]


class P_CNN_DIFFS(_EPNetwork):
    """Convolutional EP network (VGG-5) with differential-pair synapses.

    With softmax=True the last linear layer is a readout outside the dynamical
    system (as in Laborieux et al.), so there is no output neuron layer."""

    def __init__(self, in_size, channels, kernels, strides, fc, pools, paddings,
                 activation=my_hard_sig, softmax=False, pfault=0.0, wmin=0.0, wmax=1.0,
                 fault_seed=None, wmin_per_layer=None, wmax_per_layer=None,
                 bias=True, diff_bias=False):
        super().__init__()
        self.in_size = in_size
        self.channels, self.kernels, self.strides = channels, kernels, strides
        self.paddings, self.fc, self.pools = paddings, fc, pools
        self.nc = fc[-1]
        self.activation = activation
        self.softmax = softmax
        self.pfault, self.wmin, self.wmax = pfault, wmin, wmax
        self.wmin_per_layer, self.wmax_per_layer = wmin_per_layer, wmax_per_layer
        self.diff_bias = diff_bias
        self.fault_seed = fault_seed
        self._stuck_high_value = 2.0 * wmax
        self._faults_configured = False
        self.supports_repair = True

        self.synapses = nn.ModuleList()
        for idx in range(len(channels) - 1):
            self.synapses.append(SimpleDiffConv2d(channels[idx], channels[idx + 1], kernels[idx],
                                                  stride=strides[idx], padding=paddings[idx],
                                                  bias=bias, diff_bias=diff_bias))
        size = self._conv_output_size()
        fc_layers = [size * size * channels[-1]] + fc
        for idx in range(len(fc)):
            self.synapses.append(SimpleDiffLinear(fc_layers[idx], fc_layers[idx + 1],
                                                  bias=bias, diff_bias=diff_bias))
        self.configure_faults(resample=True)

    def _conv_output_size(self, upto=None):
        size = self.in_size
        n = len(self.channels) - 1 if upto is None else upto
        for idx in range(n):
            size = int((size + 2 * self.paddings[idx] - self.kernels[idx]) / self.strides[idx] + 1)
            if self.pools[idx].__class__.__name__.find('Pool') != -1:
                size = int((size - self.pools[idx].kernel_size) / self.pools[idx].stride + 1)
        return size

    def Phi(self, x, y, neurons, beta, criterion, beta_r_h=0.0, beta_r_out=0.0,
            N_hidden=1.0, repair_targets_h_class=None, repair_target_out_class=None):
        mbs = x.size(0)
        conv_len = len(self.kernels)
        # with a softmax readout the last synapse is not part of the energy
        n_energy = len(self.synapses) - (1 if self.softmax else 0)
        layers = [x] + neurons
        labels = y.view(-1).long()
        phi = 0.0

        for idx in range(conv_len):
            drive = self.pools[idx](self.synapses[idx](layers[idx]))
            phi += torch.sum(drive * layers[idx + 1], dim=(1, 2, 3)).squeeze()
        for idx in range(conv_len, n_energy):
            drive = self.synapses[idx](layers[idx].view(mbs, -1))
            phi += torch.sum(drive * layers[idx + 1], dim=1).squeeze()

        if beta != 0.0:
            if self.softmax:
                readout = self.synapses[-1](layers[-1].view(mbs, -1))
                L = criterion(readout.float(), labels).squeeze()
            elif criterion.__class__.__name__.find('MSE') != -1:
                y_onehot = F.one_hot(labels, num_classes=self.nc)
                L = 0.5 * criterion(layers[-1].float(), y_onehot.float()).sum(dim=1).squeeze()
            else:
                L = criterion(layers[-1].float(), labels).squeeze()
            phi -= beta * L

        return self._subtract_star(phi, neurons, labels, beta_r_h, beta_r_out, N_hidden,
                                   repair_targets_h_class, repair_target_out_class)

    def init_neurons(self, mbs, device):
        mode = getattr(self, 'neuron_init', 'zeros')
        neurons = []
        for idx in range(len(self.channels) - 1):
            size = self._conv_output_size(upto=idx + 1)
            shape = (mbs, self.channels[idx + 1], size, size)
            init = torch.rand if mode == 'rand' else torch.zeros
            neurons.append(init(shape, requires_grad=True, device=device))
        n_fc = len(self.fc) - 1 if self.softmax else len(self.fc)
        for idx in range(n_fc):
            neurons.append(torch.zeros((mbs, self.fc[idx]), requires_grad=True, device=device))
        return neurons


# ---------------------------------------------------------------------------
# Training and evaluation
# ---------------------------------------------------------------------------

def predict(model, neurons, mbs):
    if not model.softmax:
        return torch.argmax(neurons[-1], dim=1).squeeze()
    # softmax readout of the penultimate layer
    return torch.argmax(F.softmax(model.synapses[-1](neurons[-1].view(mbs, -1)), dim=1), dim=1).squeeze()


def evaluate(model, loader, T, device):
    """Free-phase accuracy after T steps. Returns the number of correct samples."""
    model.eval()
    correct = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        neurons = model(x, y, model.init_neurons(x.size(0), device), T)
        correct += (y == predict(model, neurons, x.size(0))).sum().item()
    phase = 'Train' if loader.dataset.train else 'Test'
    print(phase + ' accuracy :\t', round(correct / len(loader.dataset), 4))
    return correct


def _save_checkpoint(model, optimizer, scheduler, train_acc, test_acc, best, epoch, path, suffix):
    ckpt = {'model_state_dict': model.state_dict(), 'opt': optimizer.state_dict(),
            'train_acc': train_acc, 'test_acc': test_acc, 'best': best, 'epoch': epoch,
            'scheduler': scheduler.state_dict() if scheduler is not None else None}
    torch.save(ckpt, f"{path}/{suffix[0]}")
    torch.save(model, f"{path}/{suffix[1]}")


def train(model, optimizer, train_loader, test_loader, T1, T2, betas, device, epochs, criterion,
          random_sign=False, save=False, path='', checkpoint=None, thirdphase=False,
          scheduler=None, collect_class_states=False, num_classes=None, states_tag='pre_fault',
          beta_r_h=0.0, beta_r_out=0.0, N_hidden=1.0, repair_targets_h_class=None,
          repair_target_out_class=None, eval_every=1):
    """EP training. The free phase (beta_1) carries no repair term; the nudged
    phase(s) carry the task nudge plus the STAR nudge when targets are given."""
    mbs = train_loader.batch_size
    start = time.time()
    iter_per_epochs = math.ceil(len(train_loader.dataset) / mbs)
    beta_1, beta_2 = betas
    run_acc = 0.0

    if collect_class_states and num_classes is None:
        raise ValueError('num_classes must be provided when collect_class_states is True')
    if checkpoint is None:
        train_acc, test_acc, best, epoch_sofar = [10.0], [10.0], 0.0, 0
    else:
        train_acc, test_acc = checkpoint['train_acc'], checkpoint['test_acc']
        best, epoch_sofar = checkpoint['best'], checkpoint['epoch']

    star_h = beta_r_h if repair_targets_h_class is not None else 0.0
    star_out = beta_r_out if repair_target_out_class is not None else 0.0
    star = dict(N_hidden=N_hidden, repair_targets_h_class=repair_targets_h_class,
                repair_target_out_class=repair_target_out_class)

    for epoch in range(epochs):
        run_correct, run_total = 0, 0
        model.train()
        epoch_id = epoch_sofar + epoch + 1

        for idx, (x, y) in enumerate(train_loader):
            x, y = x.to(device), y.to(device)

            # free phase
            neurons = model.init_neurons(x.size(0), device)
            neurons = model(x, y, neurons, T1, beta=beta_1, criterion=criterion)
            neurons_1 = copy(neurons)

            with torch.no_grad():
                run_correct += (y == predict(model, neurons, x.size(0))).sum().item()
                run_total += x.size(0)

            if random_sign and beta_1 == 0.0:
                rnd_sgn = 2 * np.random.randint(2) - 1
                betas = beta_1, rnd_sgn * beta_2
                beta_1, beta_2 = betas

            # nudged phase (task nudge + STAR nudge)
            neurons = model(x, y, neurons, T2, beta=beta_2, criterion=criterion,
                            beta_r_h=star_h, beta_r_out=star_out, **star)
            neurons_2 = copy(neurons)

            if thirdphase:
                # symmetric estimate: second nudged phase at -beta from the free equilibrium
                neurons = copy(neurons_1)
                neurons = model(x, y, neurons, T2, beta=-beta_2, criterion=criterion,
                                beta_r_h=-star_h, beta_r_out=-star_out, **star)
                neurons_3 = copy(neurons)
                model.compute_syn_grads(x, y, neurons_2, neurons_3, (beta_2, -beta_2), criterion)
            else:
                model.compute_syn_grads(x, y, neurons_1, neurons_2, betas, criterion)

            optimizer.step()
            model.enforce_faults()

            if (idx % (iter_per_epochs // 10) == 0) or (idx == iter_per_epochs - 1):
                run_acc = run_correct / run_total
                print('Epoch :', round(epoch_sofar + epoch + (idx / iter_per_epochs), 2),
                      '\tRun train acc :', round(run_acc, 3), '\t(' + str(run_correct) + '/' + str(run_total) + ')\t',
                      timeSince(start, ((idx + 1) + epoch * iter_per_epochs) / (epochs * iter_per_epochs)))

        if scheduler is not None and epoch + epoch_sofar < scheduler.T_max:
            scheduler.step()

        if (epoch_id % eval_every == 0) or (epoch == epochs - 1):
            final_train_acc = evaluate(model, train_loader, T1, device) / len(train_loader.dataset)
            test_correct = evaluate(model, test_loader, T1, device)
            test_acc_t = test_correct / len(test_loader.dataset)
        else:
            final_train_acc, test_correct, test_acc_t = run_acc, None, None
            print(f"[INFO] Skipping full evaluation at epoch {epoch_id} (eval_every={eval_every})")

        if save:
            train_acc.append(100 * final_train_acc)
            test_acc.append(100 * test_acc_t if test_acc_t is not None else test_acc[-1])
            if test_correct is not None:
                if test_correct > best:
                    best = test_correct
                    _save_checkpoint(model, optimizer, scheduler, train_acc, test_acc, best,
                                     epoch_id, path, ('checkpoint.tar', 'model.pt'))
                _save_checkpoint(model, optimizer, scheduler, train_acc, test_acc, best,
                                 epoch_id, path, ('checkpoint_latest.tar', 'model_latest.pt'))
            plot_acc(train_acc, test_acc, path)

    if collect_class_states:
        print("[INFO] Collecting free-phase class-wise means...")
        means_by_class, counts, n_samples = collect_free_phase_class_means(
            model, train_loader, T1, device, num_classes)
        payload = {'means_by_class': [m.detach().cpu() for m in means_by_class],
                   'counts': counts.detach().cpu(), 'n_classes': num_classes,
                   'n_samples': int(n_samples)}
        out_path = f"{path}/{states_tag}_class_states_mean.pt" if path else f"{states_tag}_class_states_mean.pt"
        torch.save(payload, out_path)
        print(f"[INFO] Saved class-wise free-phase means to {out_path}")

    if save:
        _save_checkpoint(model, optimizer, scheduler, train_acc, test_acc, best,
                         epochs, path, ('final_checkpoint.tar', 'final_model.pt'))
