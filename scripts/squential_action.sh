#!/bin/bash
#SBATCH -J Stand-In-Inference     # 作业名
#SBATCH -p GPU-8A100              # 分区名
#SBATCH -N 1                      # 节点数
#SBATCH -n 1                      # 任务数
#SBATCH -c 32                     # CPU核数 (4张卡 x 8核 = 32核)
#SBATCH --qos=gpu_8a100           # 队列qos
#SBATCH --gres=gpu:a100:1         # 申请 4 张 A100
#SBATCH -t 2-05:00:00             # 最长运行时间
#SBATCH -o logs/slurm-%x-%j.out   # 标准输出日志
#SBATCH -e logs/slurm-%x-%j.err   # 错误日志
# ================= 环境准备 =================
source ~/.bashrc
module load cuda/12.8
module load anaconda/3/24.06
eval "$(conda shell.bash hook)"
conda activate Stand-In

ROOT_DIR="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In"
cd $ROOT_DIR || exit 1
echo "当前项目路径是: $ROOT_DIR"

# ================= 限制线程数 =================
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export OMP_PROC_BIND=false
export KMP_AFFINITY=disabled
ulimit -u 65535 2>/dev/null || true

echo "启动 GPU 0 任务..."
python infer_batch.py \
    --json_path "dataset/vip200k_test_timeline_split.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 \
    --num_frames 33