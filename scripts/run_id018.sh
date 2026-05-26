#!/bin/bash
#SBATCH -J id018
#SBATCH -p GPU-8A100
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --qos=gpu_8a100
#SBATCH --gres=gpu:a100:1
#SBATCH -t 02:00:00
#SBATCH -o logs/id018_%j.out
#SBATCH -e logs/id018_%j.err

source ~/.bashrc
module load cuda/12.8
module load anaconda/3/24.06
eval "$(conda shell.bash hook)"
conda activate Stand-In

cd /home/zdmaogroup/liuzhike/ACM-MM/Stand-In || exit 1

export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export OMP_PROC_BIND=false
export KMP_AFFINITY=disabled

python infer_batch.py \
    --start_id id018 \
    --end_id id018 \
    --json_path "dataset/vip200k_test_timeline.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9

echo "id018 finished"
