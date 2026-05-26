#!/bin/bash
#SBATCH -J Stand-In-Inference     # Job name
#SBATCH -p GPU-8A100              # Partition name
#SBATCH -N 1                      # Number of nodes
#SBATCH -n 1                      # Number of tasks
#SBATCH -c 32                     # CPU cores (4 cards x 8 cores = 32 cores)
#SBATCH --qos=gpu_8a100           # QoS
#SBATCH --gres=gpu:a100:4         # Request 4 A100 GPUs
#SBATCH -t 2-05:00:00             # Max runtime (2 days 5 hours)
#SBATCH -o logs/slurm-%x-%j.out   # Standard output log
#SBATCH -e logs/slurm-%x-%j.err   # Error log

# ================= Environment setup =================
source ~/.bashrc
module load cuda/12.8
module load anaconda/3/24.06
eval "$(conda shell.bash hook)"
conda activate Stand-In

ROOT_DIR="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In"
cd $ROOT_DIR || exit 1
echo "Current project directory: $ROOT_DIR"

# ================= Limit threads =================
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export OMP_PROC_BIND=false
export KMP_AFFINITY=disabled
ulimit -u 65535 2>/dev/null || true

# ================= Parallel inference (4 tasks, staggered start) =================
# ID ranges: id001-id050, id051-id100, id101-id150, id151-id200
echo "Starting GPU 0 task (id001-id050)..."
CUDA_VISIBLE_DEVICES=0 python infer_standin.py \
    --start_id id001 \
    --end_id id050 \
    --json_path "dataset/standin_concat.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &
sleep 10

echo "Starting GPU 1 task (id051-id100)..."
CUDA_VISIBLE_DEVICES=1 python infer_standin.py \
    --start_id id051 \
    --end_id id100 \
    --json_path "dataset/standin_concat.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &
sleep 10

echo "Starting GPU 2 task (id101-id150)..."
CUDA_VISIBLE_DEVICES=2 python infer_standin.py \
    --start_id id101 \
    --end_id id150 \
    --json_path "dataset/standin_concat.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &
sleep 10

echo "Starting GPU 3 task (id151-id200)..."
CUDA_VISIBLE_DEVICES=3 python infer_standin.py \
    --start_id id151 \
    --end_id id200 \
    --json_path "dataset/standin_concat.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 &

echo "All 4 tasks have been submitted, waiting for completion..."
wait
echo "All tasks have been completed!"
