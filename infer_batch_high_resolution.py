import os
import json
import torch
import argparse
from data.video import save_video
from wan_loader import load_wan_pipe
from models.set_condition_branch import set_stand_in
from preprocessor import FaceProcessor

def main():
    parser = argparse.ArgumentParser(description="Batch Inference from JSON")

    # JSON 路径
    parser.add_argument(
        "--json_path",
        type=str,
        default="dataset/vip200k_test_timeline.json",
        help="Path to the JSON file containing evaluation data",
    )
    
    # === 指定处理的 ID 区间 ===
    parser.add_argument("--start_id", type=str, default=None, help="起始 ID (包含)，例如 id001")
    parser.add_argument("--end_id", type=str, default=None, help="结束 ID (包含)，例如 id050")
    # ===================================

    # 保留模型和生成的通用参数
    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--num_frames", type=int, default=81, help="num_frames of videos")
    parser.add_argument("--num_inference_steps", type=int, default=20, help="Number of inference steps")
    parser.add_argument("--wan_version", type=str, default="2.1", help="Wan version")
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走",
        help="Negative prompt to avoid unwanted features",
    )
    parser.add_argument("--tiled", action="store_true", help="Enable tiled mode")
    parser.add_argument("--fps", type=int, default=16, help="Frames per second for output video")
    parser.add_argument("--quality", type=int, default=9, help="Output video quality (1-9)")
    
    # 模型路径参数
    parser.add_argument("--base_path", type=str, default="checkpoints/Wan2.1/t2v", help="Path to base model checkpoint")
    parser.add_argument("--stand_in_path", type=str, default="checkpoints/Stand-In/", help="Path to LoRA weights checkpoint")
    parser.add_argument("--antelopv2_path", type=str, default="checkpoints/antelopev2", help="Path to AntelopeV2 model checkpoint")

    args = parser.parse_args()

    # ==========================================
    # 1. 读取并过滤 JSON 数据
    # ==========================================
    if not os.path.exists(args.json_path):
        raise FileNotFoundError(f"找不到 JSON 文件: {args.json_path}")

    with open(args.json_path, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    # 核心过滤逻辑：根据 start_id 和 end_id 截取任务
    filtered_data = []
    for item in eval_data:
        current_id = item.get("id_index", "")
        # 如果当前 ID 小于 start_id，跳过
        if args.start_id and current_id < args.start_id:
            continue
        # 如果当前 ID 大于 end_id，跳过
        if args.end_id and current_id > args.end_id:
            continue
        filtered_data.append(item)

    eval_data = filtered_data
    total_tasks = len(eval_data)
    
    if total_tasks == 0:
        print(f"⚠️ 警告: 在指定的区间 [{args.start_id} - {args.end_id}] 内没有找到任何任务。")
        return

    print(f">>> 开始处理区间: {args.start_id or '开头'} 到 {args.end_id or '结尾'}，共计 {total_tasks} 个任务。\n")

    # ==========================================
    # 2. 初始化并加载所有模型 (仅加载一次)
    # ==========================================
    print(">>> 正在加载 FaceProcessor...")
    face_processor = FaceProcessor(antelopv2_path=args.antelopv2_path)

    print(f">>> 正在加载 WanPipe (版本: {args.wan_version})...")
    pipe = load_wan_pipe(base_path=args.base_path, wan_version=args.wan_version, torch_dtype=torch.bfloat16)

    print(">>> 正在注入 Stand-In 权重...")
    set_stand_in(
        pipe,
        model_path=args.stand_in_path,
        wan_version=args.wan_version
    )
    print(">>> 所有模型加载完毕，准备开始批量推理！\n")



    # ==========================================
    # 3. 开始循环推理
    # ==========================================
    for i, item in enumerate(eval_data):
        id_index = item.get("id_index", f"unknown_{i}")
        ref_img_path = item["ref_img_path"]
        video_path = item["video_path"]
        prompt = item["prompt"]

        print(f"[{i+1}/{total_tasks}] 正在处理 ID: {id_index} | 目标视频: {video_path}")

        # 检查参考图是否存在
        if not os.path.exists(ref_img_path):
            print(f"⚠️ 警告: 找不到参考图 {ref_img_path}，跳过此条目。\n")
            continue

        # 自动创建输出文件夹
        output_dir = os.path.dirname(video_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        # 检查视频是否已经生成过 (支持断点续传)
        if os.path.exists(video_path):
            print(f"✅ 视频已存在，跳过: {video_path}\n")
            continue

        try:
            # 提取人脸特征
            ip_image = face_processor.process(ref_img_path)

            # 运行 pipeline
            video = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                seed=args.seed,
                ip_image=ip_image,
                num_inference_steps=args.num_inference_steps,
                tiled=args.tiled,
                num_frames=args.num_frames,
                height=720,
                width=1280
            )
            
            # 保存视频
            save_video(video, video_path, fps=args.fps, quality=args.quality)
            print(f"🎉 成功保存: {video_path}\n")

        except Exception as e:
            print(f"❌ 生成失败 ({id_index}): {e}\n")
            continue

    print(">>> 所有任务处理完毕！")

if __name__ == "__main__":
    # 为了避免之前的绑核报错，直接在 Python 内部设置环境变量
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["KMP_AFFINITY"] = "disabled"
    
    main()