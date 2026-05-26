#!/bin/bash
#SBATCH -J StandIn-Track1           # Job name
#SBATCH -p GPU-8A100                # Partition name
#SBATCH -N 1                        # Number of nodes
#SBATCH -n 1                        # Number of tasks
#SBATCH -c 32                       # CPU cores
#SBATCH --qos=gpu_8a100             # QoS
#SBATCH --gres=gpu:a100:4           # Request 4 A100 GPUs
#SBATCH -t 2-05:00:00               # Max runtime
#SBATCH -o logs/slurm-%x-%j.out    # Standard output log
#SBATCH -e logs/slurm-%x-%j.err    # Error log

# ================= Environment setup =================
source ~/.bashrc
module load cuda/12.8
module load anaconda/3/24.06
eval "$(conda shell.bash hook)"
conda activate Stand-In

ROOT_DIR="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In"
cd $ROOT_DIR || exit 1
echo "Current project directory: $ROOT_DIR"

mkdir -p logs

# ================= Limit threads =================
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export OMP_PROC_BIND=false
export KMP_AFFINITY=disabled
ulimit -u 65535 2>/dev/null || true

JSON_PATH="dataset/IPVG2026_standin_track1.json"

# ================= Parallel inference (4 GPUs) =================
echo "Starting GPU 0 task (id001-id050)..."
CUDA_VISIBLE_DEVICES=0 python infer_batch_high_resolution.py \
    --json_path "$JSON_PATH" \
    --start_id id001 \
    --end_id   id050 \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --stand_in_path "checkpoints/Stand-In/" \
    --antelopv2_path "checkpoints/antelopev2" \
    --num_frames 81 \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &
sleep 10

echo "Starting GPU 1 task (id051-id100)..."
CUDA_VISIBLE_DEVICES=1 python infer_batch_high_resolution.py \
    --json_path "$JSON_PATH" \
    --start_id id051 \
    --end_id   id100 \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --stand_in_path "checkpoints/Stand-In/" \
    --antelopv2_path "checkpoints/antelopev2" \
    --num_frames 81 \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &
sleep 10

echo "Starting GPU 2 task (id101-id150)..."
CUDA_VISIBLE_DEVICES=2 python infer_batch_high_resolution.py \
    --json_path "$JSON_PATH" \
    --start_id id101 \
    --end_id   id150 \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --stand_in_path "checkpoints/Stand-In/" \
    --antelopv2_path "checkpoints/antelopev2" \
    --num_frames 81 \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &
sleep 10

echo "Starting GPU 3 task (id151-id200)..."
CUDA_VISIBLE_DEVICES=3 python infer_batch_high_resolution.py \
    --json_path "$JSON_PATH" \
    --start_id id151 \
    --end_id   id200 \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --stand_in_path "checkpoints/Stand-In/" \
    --antelopv2_path "checkpoints/antelopev2" \
    --num_frames 81 \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &

echo "All 4 tasks submitted, waiting for completion..."
wait
echo "All tasks completed!"
