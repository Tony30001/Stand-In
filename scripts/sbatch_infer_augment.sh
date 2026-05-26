#!/bin/bash
#SBATCH -J Stand-In-Inference     # 作业名
#SBATCH -p GPU-8A100              # 分区名
#SBATCH -N 1                      # 节点数
#SBATCH -n 1                      # 任务数
#SBATCH -c 8                     # CPU核数 (1张卡 x 8核 = 8核)
#SBATCH --qos=gpu_8a100           # 队列qos
#SBATCH --gres=gpu:a100:1         # 申请 1 张 A100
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

# ================= 并行推理 (4个任务，错峰启动) =================
# ID区间划分: id001-id050, id051-id100, id101-id150, id151-id200

# python infer_batch.py \
#     --start_id id001 \
#     --end_id id050 \
#     --json_path "dataset/vip200k_test_track_Facial_augment.json" \
#     --wan_version "2.2" \
#     --base_path "checkpoints/Wan2.2-T2V-A14B" \
#     --fps 16 \
#     --seed 42 \
#     --num_inference_steps 40 \
#     --quality 9 


# python infer_batch.py \
#     --start_id id051 \
#     --end_id id100 \
#     --json_path "dataset/vip200k_test_track_Facial_augment.json" \
#     --wan_version "2.2" \
#     --base_path "checkpoints/Wan2.2-T2V-A14B" \
#     --fps 16 \
#     --seed 42 \
#     --num_inference_steps 40 \
#     --quality 9 

# python infer_batch.py \
#     --start_id id101 \
#     --end_id id150 \
#     --json_path "dataset/vip200k_test_track_Facial_augment.json" \
#     --wan_version "2.2" \
#     --base_path "checkpoints/Wan2.2-T2V-A14B" \
#     --fps 16 \
#     --seed 42 \
#     --num_inference_steps 40 \
#     --quality 9 

python infer_batch.py \
    --start_id id151 \
    --end_id id200 \
    --json_path "dataset/vip200k_test_track_Facial_augment.json" \
    --wan_version "2.2" \
    --base_path "checkpoints/Wan2.2-T2V-A14B" \
    --fps 16 \
    --seed 42 \
    --num_inference_steps 40 \
    --quality 9 