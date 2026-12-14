#!/bin/bash
# A short bf16 training on one A100 of Berzelius: the defaults at half a rank's size (vec.num_envs=64 and a minibatch of
# 196,608, what the dev PC runs, docs/speed.md section 6.1), without log replay (its nuPlan scenario store is not on
# Berzelius), 200 epochs (about 1.7 B samples). It measures SPS, rollout and update time on an A100 and a thin node's
# 16 cores, and shows that a training learns there. Builds spc_train in build/a100, as a100_gpu_tests.sh does.
# Submit from the repository's root (experiments/logs/ must exist):
#   sbatch tools/berzelius/a100_train_short.sh
# RUN_NAME (default a100_short_bf16) names experiments/<RUN_NAME>; EPOCHS (default 200) the length.
#SBATCH -A berzelius-2026-211
#SBATCH --gpus=1
#SBATCH -C thin
#SBATCH -t 00:45:00
#SBATCH -J spc-a100-train-short
#SBATCH -o experiments/logs/%x-%j.out
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:-.}"
RUN_NAME=${RUN_NAME:-a100_short_bf16}
EPOCHS=${EPOCHS:-200}
git log --oneline -1
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv
echo "cpus: $(nproc)"
export PATH=$PWD/toolchain/cmake-4.5.1/bin:$PATH
module load buildenv-gcccuda/12.4.1-gcc13.3.0
GXX13=$(which g++)
module unload buildenv-gcccuda/12.4.1-gcc13.3.0
B=build/a100
cmake --preset release -B "$B" -DCMAKE_CUDA_HOST_COMPILER="$GXX13" -DSPC_HOST_MARCH=x86-64-v3 \
    "-DSPC_SIM_ARCH_FLAGS=-march=x86-64-v3;-mtune=znver2" 2>&1 | tail -1
cmake --build "$B" --target spc_train -j "${SLURM_CPUS_ON_NODE:-16}" > "experiments/logs/a100-train-build-$SLURM_JOB_ID.txt" 2>&1 \
    || { tail -30 "experiments/logs/a100-train-build-$SLURM_JOB_ID.txt"; exit 1; }
echo "build: $(grep -c 'warning:' "experiments/logs/a100-train-build-$SLURM_JOB_ID.txt" || true) warnings"
# bf16: the A100 has no FP8 (policy_set_fp8 refuses it below compute capability 12.0)
"$B/src/app/spc_train" train \
    extensions.fp8_emulation=disabled extensions.fp8_kernels=emulated \
    extensions.log_replay=false \
    vec.num_envs=64 train.minibatch_size=196608 train.max_minibatch_size=196608 \
    train.stop_after_epochs="$EPOCHS" \
    train.data_dir="experiments/$RUN_NAME" run_name="$RUN_NAME" tb=true
