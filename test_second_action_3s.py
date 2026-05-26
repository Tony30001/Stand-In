# -*- coding: utf-8 -*-
import os
os.environ["NO_ALBUMENTATIONS_UPDATE"] = "1"
os.environ["OMP_NUM_THREADS"] = "8"
os.environ["MKL_NUM_THREADS"] = "8"
os.environ["ONNXRT_THREAD_AFFINITY"] = "0"
os.environ["ORT_DISABLE_THREAD_AFFINITY"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import torch
import cv2
from data.video import save_video
from wan_loader import load_wan_pipe
from models.set_condition_branch import set_stand_in
from preprocessor import FaceProcessor
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--first_action_video", type=str, required=True, help="第一个动作视频（提取尾帧作为首帧）")
parser.add_argument("--id_image", type=str, required=True, help="身份参考图路径")
parser.add_argument("--prompt", type=str, required=True, help="第二个动作的文本描述")
parser.add_argument("--output", type=str, default="test/output/test_3s.mp4")
parser.add_argument("--fps", type=int, default=25)
parser.add_argument("--duration", type=float, default=3.0)
parser.add_argument("--vace_path", type=str, default="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In/checkpoints/Wan2.1/vace/")
parser.add_argument("--stand_in_path", type=str, default="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In/checkpoints/Stand-In/")
parser.add_argument("--antelopv2_path", type=str, default="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In/checkpoints/antelopev2")
parser.add_argument("--vace_scale", type=float, default=0.9)
parser.add_argument("--num_inference_steps", type=int, default=20)
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--tiled", action="store_true")

args = parser.parse_args()

target_frames = int(args.fps * args.duration)
print(f"🎯 目标时长: {args.duration}s @ {args.fps}fps → {target_frames} 帧")

# 1. 提取第一个动作视频的尾帧作为首帧图像
def extract_last_frame(video_path):
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, total - 1)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise ValueError(f"无法读取尾帧: {video_path}")
    frame_path = "temp_first_frame.png"
    cv2.imwrite(frame_path, frame)
    print(f"✅ 提取首帧: {frame_path}")
    return frame_path

first_frame_path = extract_last_frame(args.first_action_video)

# 2. 处理身份图像，提取人脸特征
face_processor = FaceProcessor(antelopv2_path=args.antelopv2_path)
ip_image = face_processor.process(args.id_image)

# 3. 加载 Wan2.1 + VACE 模型
pipe = load_wan_pipe(
    wan_version='2.1',
    base_path=args.vace_path,
    use_vace=True,
    torch_dtype=torch.bfloat16
)

# 4. 加载 Stand-In LoRA
try:
    set_stand_in(pipe, model_path=args.stand_in_path)
    print("✅ Stand-In LoRA 加载完成")
except Exception as e:
    print(f"⚠️ Stand-In 加载失败: {e}")

# 5. 生成视频（正确的参数组合）
print(f"🚀 生成中... Prompt: {args.prompt[:80]}...")
video = pipe(
    prompt=args.prompt,
    vace_reference_image=first_frame_path,   # ✅ 首帧
    ip_image=ip_image,                       # ✅ 身份保持
    negative_prompt=(
        "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，"
        "最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，画得不好的手部，画得不好的脸部，"
        "畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
    ),
    vace_scale=args.vace_scale,
    seed=args.seed,
    num_inference_steps=args.num_inference_steps,
    tiled=args.tiled,
    num_frames=target_frames,
)

print(f"✅ 返回视频帧数: {len(video)}")
save_video(video, args.output, fps=args.fps, quality=9)
print(f"✅ 已保存: {args.output}")

# 清理临时文件
if os.path.exists("temp_first_frame.png"):
    os.remove("temp_first_frame.png")