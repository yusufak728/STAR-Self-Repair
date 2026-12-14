#!/usr/bin/env bash
# MLP-1H and MLP-2H on MNIST.
#   bash scripts/mnist_mlp.sh 1H
#   bash scripts/mnist_mlp.sh 2H
# 1) train a fault-free model and store the STAR targets
# 2) inject faults at each rate and retrain for 1 epoch, without and with STAR
set -euo pipefail
cd "$(dirname "$0")/.."

ARCH=${1:-1H}
GPU=${GPU:-0}
PCT=${PCT:-99}                       # percentile used for wmax (wmin = wmax / 100)
SEEDS="40 42 44 46 48"
PFAULTS="0.5 0.6 0.7 0.8 0.9"

if [ "$ARCH" = "1H" ]; then
    ARCHI="784 512 10"; LRS="0.25 0.15"
    BETAS="0.0 0.1"; T1=30; T2=10; EPOCHS=30
else
    ARCHI="784 512 512 10"; LRS="0.2 0.1 0.05"
    BETAS="0.0 0.5"; T1=100; T2=20; EPOCHS=50
fi

COMMON="--model MLP_DIFFS --task MNIST --archi $ARCHI --act mysig --loss mse --optim sgd \
        --mbs 20 --T1 $T1 --T2 $T2 --betas $BETAS --thirdphase --lrs $LRS --device $GPU"

# 1) fault-free training + STAR targets
python main.py $COMMON --epochs $EPOCHS --seed 0 --save --collect-class-states
RUN=$(ls -td results/EP/mse/*/*/ | head -1)
BOUNDS=$(python compute_bounds.py --load-path "$RUN" --percentiles $PCT | grep -- '^--w' | tr '\n' ' ')
echo "trained model: $RUN"

# 2) fault injection + retraining
for PF in $PFAULTS; do
  for S in $SEEDS; do
    FAULT="--load-path $RUN --pfault $PF --fault-seed $S --seed $S $BOUNDS --epochs 1 --save --log"
    python main.py $COMMON $FAULT                                   # no STAR
    python main.py $COMMON $FAULT --use_class_targets \
        --class_targets_path "$RUN/pre_fault_class_states_mean.pt" \
        --use_out_target --beta_r 4 --beta_r_out 4                  # STAR
  done
done
