# -*- coding: utf-8 -*-
import os
import json
import glob

def generate_eval_json(testset_dir, video_base_dir, output_json_path):
    """
    Traverse the test set and generate the JSON list required for evaluation.

    :param testset_dir: Root directory of the test set (contains id001 to id200)
    :param video_base_dir: Root directory where generated videos are stored
    :param output_json_path: Output JSON file path
    """
    eval_data = []

    # Get all folders starting with 'id' and sort them (id001, id002...)
    id_folders = sorted([
        d for d in os.listdir(testset_dir)
        if os.path.isdir(os.path.join(testset_dir, d)) and d.startswith('id')
    ])

    for id_folder in id_folders:
        id_path = os.path.join(testset_dir, id_folder)

        # 1. Determine reference image path (assumed to be named image.png)
        ref_img_path = os.path.join(id_path, "image.png")
        if not os.path.exists(ref_img_path):
            print(f"?? Warning: Image not found {ref_img_path}, skipping this ID")
            continue

        # 2. Get all prompt*.txt files under this id
        prompt_files = sorted(glob.glob(os.path.join(id_path, "prompt*.txt")))

        for prompt_file in prompt_files:
            # Extract prompt number, e.g., "prompt1" from "prompt1.txt"
            prompt_name = os.path.splitext(os.path.basename(prompt_file))[0]

            # Read prompt text content
            with open(prompt_file, 'r', encoding='utf-8') as f:
                prompt_text = f.read().strip()

            # 3. Build expected video storage path
            # Assume video naming rule: video_base_dir/Stand-In_WAN2.2/id001_prompt1.mp4
            # Note: Adjust the string concatenation according to your actual inference script's saving logic
            video_filename = f"{id_folder}_{prompt_name}.mp4"
            video_path = os.path.join(video_base_dir, video_filename)

            # 4. Assemble into the required dictionary format
            record = {
                "id_index": id_folder,
                "ref_img_path": ref_img_path,
                "video_path": video_path,
                "prompt": prompt_text
            }
            eval_data.append(record)

    # Write data to JSON file
    with open(output_json_path, 'w', encoding='utf-8') as f:
        # ensure_ascii=False ensures Chinese prompts are not escaped to Unicode
        json.dump(eval_data, f, indent=4, ensure_ascii=False)

    print(f"? Successfully generated JSON!")
    print(f"   - Total: {len(eval_data)} records")
    print(f"   - Path: {output_json_path}")

if __name__ == "__main__":
    # ================= Configuration =================

    # 1. Path to your original test set
    TESTSET_DIR = "dataset/vip200k_test_timeline"

    # 2. Main directory where your inference script saves videos
    VIDEO_BASE_DIR = "dataset/vip200k_test_timeline_outputs"

    # 4. Final output JSON file name
    OUTPUT_JSON = f"dataset/vip200k_test_timeline.json"

    # ==========================================

    generate_eval_json(
        testset_dir=TESTSET_DIR,
        video_base_dir=VIDEO_BASE_DIR,
        output_json_path=OUTPUT_JSON
    )