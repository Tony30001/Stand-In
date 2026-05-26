# -*- coding: utf-8 -*-
import os
import json
import glob
import argparse

def main():
    parser = argparse.ArgumentParser(description="Generate JSON task list for second action inference")
    parser.add_argument("--dataset_root", type=str,
                        default="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In/dataset/vip200k_test_timeline",
                        help="Root directory containing id* subdirectories")
    parser.add_argument("--first_action_output_dir", type=str,
                        default="/home/zdmaogroup/liuzhike/ACM-MM/Stand-In/dataset/vip200k_test_timeline_split_outputs",
                        help="Directory containing first action videos")
    parser.add_argument("--output_json", type=str,
                        default="vip200k_second_action_tasks.json",
                        help="Output JSON file path")
    parser.add_argument("--start_id", type=str, default=None, help="Starting ID (e.g., id001)")
    parser.add_argument("--end_id", type=str, default=None, help="Ending ID (e.g., id050)")
    args = parser.parse_args()

    # Scan all id directories
    id_dirs = sorted(glob.glob(os.path.join(args.dataset_root, "id*")))
    if args.start_id:
        id_dirs = [d for d in id_dirs if os.path.basename(d) >= args.start_id]
    if args.end_id:
        id_dirs = [d for d in id_dirs if os.path.basename(d) <= args.end_id]

    print(f"Found {len(id_dirs)} ID directories")

    tasks = []
    skipped_missing_ref = 0
    skipped_missing_first_video = 0

    for id_dir in id_dirs:
        id_name = os.path.basename(id_dir)
        ref_img_path = os.path.join(id_dir, "image.png")
        if not os.path.exists(ref_img_path):
            print(f"WARNING: {id_name} missing image.png, skipping")
            skipped_missing_ref += 1
            continue

        # Find all prompt*_2.txt files
        prompt2_files = sorted(glob.glob(os.path.join(id_dir, "prompt*_2.txt")))
        for p2_file in prompt2_files:
            base_name = os.path.splitext(os.path.basename(p2_file))[0]  # e.g., prompt1_2
            first_video_name = base_name.replace("_2", "_1") + ".mp4"
            first_video_path = os.path.join(args.first_action_output_dir, f"{id_name}_{first_video_name}")

            if not os.path.exists(first_video_path):
                print(f"WARNING: {id_name} missing first action video: {first_video_path}, skipping")
                skipped_missing_first_video += 1
                continue

            with open(p2_file, 'r', encoding='utf-8') as f:
                prompt = f.read().strip()

            output_video_name = base_name + ".mp4"
            output_video_path = os.path.join(args.first_action_output_dir, f"{id_name}_{output_video_name}")

            tasks.append({
                "id_index": id_name,
                "ref_img_path": ref_img_path,
                "first_action_video": first_video_path,
                "prompt": prompt,
                "output_video": output_video_path
            })

    print("\nSummary:")
    print(f"  Valid tasks: {len(tasks)}")
    print(f"  Skipped due to missing image.png: {skipped_missing_ref}")
    print(f"  Skipped due to missing first action video: {skipped_missing_first_video}")

    with open(args.output_json, 'w', encoding='utf-8') as f:
        json.dump(tasks, f, indent=2, ensure_ascii=False)

    print(f"\nJSON saved to: {args.output_json}")

if __name__ == "__main__":
    main()
