# STAR: Astrocyte-Inspired State-Augmented Repair

Code for the paper **"STAR: Astrocyte-Inspired STate-Augmented Repair for Supervised Memristive AI Hardware Systems"** by Yusuf Ahmed Khan, Zhuangyu Han and Abhronil Sengupta (Neuromorphic Computing and Engineering, 2026).

Networks are trained with Equilibrium Propagation (EP) and every synapse is stored as a differential pair of non-negative conductances, W = W+ - W-, as it would be on a memristive crossbar. After training, a fraction of the devices is made permanently faulty: each faulty device is either stuck at zero (SA-0) or stuck at a high conductance (2 w_max). The faulted network is then retrained on chip with EP.

STAR adds one term to the EP energy during the nudged phase. Before the faults appear, we store the mean free-phase state of every layer for each class, μ_y^n. During retraining, the network is nudged toward the stored state of the current label:

```
Phi_STAR = Phi - beta * L(s, y) - beta_r * R_h - beta_r_out * R_out

R_h   = (1 / N_hidden) * sum_n 0.5 * || s_n - μ_y^n ||^2
R_out = 0.5 * || s_out - μ_y^out ||^2
```

No fault localization is needed, and the stored targets are much smaller than the model.

## Setup

```bash
git clone https://github.com/NeuroCompLab-psu/STAR-Self-Repair.git
cd STAR-Self-Repair
pip install -r requirements.txt
```

MNIST, CIFAR-10 and CIFAR-100 are downloaded by torchvision on the first run (use `--data-root` to choose where).

## Files

| File | Contents |
|---|---|
| `main.py` | command-line entry point: training, fault injection, retraining with or without STAR |
| `model_utils.py` | differential-pair layers, stuck-at fault model, EP networks (`P_MLP_DIFFS`, `P_CNN_DIFFS`), STAR energy term, training loop |
| `data_utils.py` | datasets, plotting and logging helpers |
| `compute_bounds.py` | per-layer conductance bounds (w_min, w_max) from a trained model |
| `scripts/` | end-to-end runs for MNIST, CIFAR-10 and CIFAR-100 |

## Workflow

Every experiment has the same three steps.

**1. Train a fault-free model and store the STAR targets.** `--collect-class-states` runs the free phase over the training set at the end of training and saves the class-wise means to `pre_fault_class_states_mean.pt` in the run folder.

```bash
python main.py --model CNN_DIFFS --task CIFAR10 \
    --channels 128 256 512 512 --kernels 3 3 3 3 --strides 1 1 1 1 --paddings 1 1 1 0 \
    --pools mmmm --fc 10 --act my_hard_sig --softmax --loss cel \
    --optim sgd --mmt 0.9 --lrs 0.25 0.15 0.1 0.08 0.05 --wds 3e-4 3e-4 3e-4 3e-4 3e-4 \
    --mbs 128 --T1 250 --T2 30 --betas 0.0 0.5 --thirdphase --data-aug --lr-decay \
    --epochs 120 --seed 0 --save --collect-class-states
```

The run is saved to `results/EP/<loss>/<date>/<time>_gpu<id>/`.

**2. Pick the conductance range.** w_max of each layer is a percentile of its branch conductances and w_min = w_max / 100:

```bash
python compute_bounds.py --load-path <run folder> --percentiles 99
```

**3. Inject faults and retrain.** `--load-path` loads `model.pt` from the run folder, samples faults with `--fault-seed`, and retrains. The baseline is the same command without the STAR flags.

```bash
python main.py <same model flags as above> --load-path <run folder> \
    --pfault 0.10 --fault-seed 42 --seed 42 \
    --wmin-per-layer <...> --wmax-per-layer <...> \
    --lrs 0.25 0.15 0.1 0.08 0.05 --wds 3e-4 3e-4 3e-4 3e-4 3e-4 --epochs 7 --save \
    --use_class_targets --class_targets_path <run folder>/pre_fault_class_states_mean.pt \
    --beta_r 1
```

Retraining runs are saved in a `retrain_<date>_<time>` folder inside the original run folder.

## Reproducing the paper

```bash
bash scripts/mnist_mlp.sh 1H          # MLP-1H, MNIST
bash scripts/mnist_mlp.sh 2H          # MLP-2H, MNIST
bash scripts/cifar_vgg5.sh CIFAR10    # VGG-5, CIFAR-10
bash scripts/cifar_vgg5.sh CIFAR100   # VGG-5, CIFAR-100
```

Each script trains the fault-free model, computes the conductance bounds, and then retrains under every fault rate with and without STAR over five fault seeds (40, 42, 44, 46, 48). Use `GPU=<id>` to pick the device and `PCT=<percentile>` to change the w_max percentile.

## Main options

| Option | Meaning |
|---|---|
| `--pfault` | probability that a branch device is faulty |
| `--p-high-frac` | share of faulty devices that are stuck-high (default 0.5) |
| `--fault-seed` | seed for the fault masks |
| `--wmin-per-layer`, `--wmax-per-layer` | range of healthy devices; stuck-high devices sit at 2 w_max |
| `--beta_r`, `--beta_r_out` | STAR strength on the hidden and output layers |
| `--use_out_target` | also repair the output layer (MLPs; the CNN uses a softmax readout with no output neurons) |
| `--thirdphase` | symmetric EP gradient estimate (nudged phases at +β and -β) |

Run `python main.py --help` for the full list.

## Acknowledgements

The EP training code builds on [Laborieux et al. (2021)](https://github.com/Laborieux-Axel/Equilibrium-Propagation).

## Citation

```bibtex
@article{khan2026star,
  title   = {{STAR}: Astrocyte-Inspired {ST}ate-Augmented Repair for Supervised Memristive {AI} Hardware Systems},
  author  = {Khan, Yusuf Ahmed and Han, Zhuangyu and Sengupta, Abhronil},
  journal = {Neuromorphic Computing and Engineering},
  year    = {2026}
}
```

## License

MIT, see [LICENSE](LICENSE).
