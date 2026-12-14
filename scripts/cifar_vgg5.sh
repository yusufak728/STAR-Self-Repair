#!/usr/bin/env bash
# VGG-5 on CIFAR-10 or CIFAR-100.
#   bash scripts/cifar_vgg5.sh CIFAR10
#   bash scripts/cifar_vgg5.sh CIFAR100
# 1) train a fault-free model and store the STAR targets
# 2) inject faults at each rate and retrain, without and with STAR
set -euo pipefail
cd "$(dirname "$0")/.."

TASK=${1:-CIFAR10}
GPU=${GPU:-0}
PCT=${PCT:-99}                       # percentile used for wmax (wmin = wmax / 100)
SEEDS="40 42 44 46 48"
ARCH="--channels 128 256 512 512 --kernels 3 3 3 3 --strides 1 1 1 1 --paddings 1 1 1 0 --pools mmmm"

if [ "$TASK" = "CIFAR10" ]; then
    LRS="0.25 0.15 0.1 0.08 0.05"; WDS="3e-4 3e-4 3e-4 3e-4 3e-4"
    EXTRA="--fc 10"
    EPOCHS=120; RETRAIN_EPOCHS=7
    PFAULTS="0.09 0.10 0.11 0.12 0.13"
    RETRAIN_SCHED=""
else
    LRS="0.0625 0.0375 0.025 0.02 0.0125"; WDS="5e-4 5e-4 5e-4 5e-4 5e-4"
    EXTRA="--fc 100 --norm-scale 0.757 --diffs-init-match --diff-bias --num-classes 100"
    EPOCHS=200; RETRAIN_EPOCHS=20
    PFAULTS="0.08 0.09 0.10 0.11 0.12"
    RETRAIN_SCHED="--lr-decay --lr-decay-tmax 20"
fi

COMMON="--model CNN_DIFFS --task $TASK $ARCH $EXTRA --act my_hard_sig --softmax --loss cel \
        --optim sgd --mmt 0.9 --lrs $LRS --wds $WDS --mbs 128 --T1 250 --T2 30 \
        --betas 0.0 0.5 --thirdphase --data-aug --device $GPU"

# 1) fault-free training + STAR targets
python main.py $COMMON --lr-decay --lr-decay-tmax $EPOCHS --epochs $EPOCHS --seed 0 \
    --save --collect-class-states
RUN=$(ls -td results/EP/cel/*/*/ | head -1)
BOUNDS=$(python compute_bounds.py --load-path "$RUN" --percentiles $PCT | grep -- '^--w' | tr '\n' ' ')
echo "trained model: $RUN"

# 2) fault injection + retraining
for PF in $PFAULTS; do
  for S in $SEEDS; do
    FAULT="--load-path $RUN --pfault $PF --fault-seed $S --seed $S $BOUNDS \
           --epochs $RETRAIN_EPOCHS $RETRAIN_SCHED --save --log"
    python main.py $COMMON $FAULT                                   # no STAR
    python main.py $COMMON $FAULT --use_class_targets \
        --class_targets_path "$RUN/pre_fault_class_states_mean.pt" --beta_r 1   # STAR
  done
done
