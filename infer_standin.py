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

    parser.add_argument(
        "--json_path",
        type=str,
        default="dataset/standin_concat.json",
        help="Path to the JSON file containing evaluation data",
    )
    
    parser.add_argument("--start_id", type=str, default=None, help="Starting ID (inclusive), e.g., id001")
    parser.add_argument("--end_id", type=str, default=None, help="Ending ID (inclusive), e.g., id050")

    parser.add_argument("--seed", type=int, default=0, help="Random seed for reproducibility")
    parser.add_argument("--num_frames", type=int, default=81, help="Number of frames in output video")
    parser.add_argument("--num_inference_steps", type=int, default=20, help="Number of inference steps")
    parser.add_argument("--wan_version", type=str, default="2.1", help="Wan version")
    parser.add_argument(
        "--negative_prompt",
        type=str,
        default="colorful, overexposed, static, blurry details, subtitles, style, artwork, painting, still, grayish, worst quality, low quality, JPEG artifacts, ugly, incomplete, extra fingers, poorly drawn hands, poorly drawn face, deformed, disfigured, malformed limbs, fused fingers, static scene, messy background, three legs, too many background people, walking backwards",
        help="Negative prompt to avoid unwanted features",
    )
    parser.add_argument("--tiled", action="store_true", help="Enable tiled mode")
    parser.add_argument("--fps", type=int, default=16, help="Frames per second for output video")
    parser.add_argument("--quality", type=int, default=9, help="Output video quality (1-9)")
    
    parser.add_argument("--base_path", type=str, default="checkpoints/Wan2.1/t2v", help="Path to base model checkpoint")
    parser.add_argument("--stand_in_path", type=str, default="checkpoints/Stand-In/", help="Path to Stand-In weights")
    parser.add_argument("--antelopv2_path", type=str, default="checkpoints/antelopev2", help="Path to AntelopeV2 model")

    args = parser.parse_args()

    # ========== 1. Load and filter JSON ==========
    if not os.path.exists(args.json_path):
        raise FileNotFoundError(f"JSON file not found: {args.json_path}")

    with open(args.json_path, 'r', encoding='utf-8') as f:
        eval_data = json.load(f)

    filtered_data = []
    for item in eval_data:
        current_id = item.get("id_index", "")
        if args.start_id and current_id < args.start_id:
            continue
        if args.end_id and current_id > args.end_id:
            continue
        filtered_data.append(item)

    eval_data = filtered_data
    total_tasks = len(eval_data)
    
    if total_tasks == 0:
        print(f"Warning: No tasks found in range [{args.start_id or 'start'} - {args.end_id or 'end'}].")
        return

    print(f">>> Processing range: {args.start_id or 'start'} to {args.end_id or 'end'}, total {total_tasks} tasks.\n")

    # ========== 2. Load models once ==========
    print(">>> Loading FaceProcessor...")
    face_processor = FaceProcessor(antelopv2_path=args.antelopv2_path)

    print(f">>> Loading WanPipe (version: {args.wan_version})...")
    pipe = load_wan_pipe(base_path=args.base_path, wan_version=args.wan_version, torch_dtype=torch.bfloat16)

    print(">>> Injecting Stand-In weights...")
    set_stand_in(pipe, model_path=args.stand_in_path, wan_version=args.wan_version)
    print(">>> All models loaded. Starting batch inference...\n")

    # ========== 3. Loop over tasks ==========
    for i, item in enumerate(eval_data):
        id_index = item.get("id_index", f"unknown_{i}")
        ref_img_path = item["ref_img_path"]
        video_path = item["video_path"]
        prompt = item["prompt"]

        print(f"[{i+1}/{total_tasks}] Processing ID: {id_index} | Output: {video_path}")

        if not os.path.exists(ref_img_path):
            print(f"Warning: Reference image not found: {ref_img_path}. Skipping.\n")
            continue

        output_dir = os.path.dirname(video_path)
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)

        if os.path.exists(video_path):
            print(f"Video already exists, skipping: {video_path}\n")
            continue

        try:
            ip_image = face_processor.process(ref_img_path)
            video = pipe(
                prompt=prompt,
                negative_prompt=args.negative_prompt,
                seed=args.seed,
                ip_image=ip_image,
                num_inference_steps=args.num_inference_steps,
                tiled=args.tiled,
                num_frames=args.num_frames,
            )
            save_video(video, video_path, fps=args.fps, quality=args.quality)
            print(f"Successfully saved: {video_path}\n")
        except Exception as e:
            print(f"Failed to generate for {id_index}: {e}\n")
            continue

    print(">>> All tasks completed!")

if __name__ == "__main__":
    os.environ["OMP_NUM_THREADS"] = "4"
    os.environ["MKL_NUM_THREADS"] = "4"
    os.environ["OMP_PROC_BIND"] = "false"
    os.environ["KMP_AFFINITY"] = "disabled"
    main()
