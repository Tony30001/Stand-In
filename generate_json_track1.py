import json
import os
import argparse

ROOT = "/home/zdmaogroup/liuzhike/ACM-MM/Stand-In"

parser = argparse.ArgumentParser()
parser.add_argument(
    "--images_dir",
    type=str,
    default=os.path.join(ROOT, "dataset/IPVG2026-Test-Track1/images"),
    help="Directory containing id001.webp, id002.webp, ...",
)
parser.add_argument(
    "--output_video_dir",
    type=str,
    default=os.path.join(ROOT, "dataset/IPVG2026-Test-Track1-standin-outputs"),
    help="Directory where generated videos will be saved",
)
parser.add_argument(
    "--input_json",
    type=str,
    default=os.path.join(ROOT, "dataset/IPVG2026-Test-Track1/eval.json"),
    help="Original eval.json from the dataset",
)
parser.add_argument(
    "--output_json",
    type=str,
    default=os.path.join(ROOT, "dataset/IPVG2026-Test-Track1-standin.json"),
    help="Output JSON path",
)
args = parser.parse_args()

with open(args.input_json, "r", encoding="utf-8") as f:
    data = json.load(f)

new_data = []
missing = []
for item in data:
    id_index = item["id_index"]

    # ref image: images/id001.webp
    ref_img_path = os.path.join(args.images_dir, f"{id_index}.webp")
    if not os.path.exists(ref_img_path):
        missing.append(ref_img_path)

    # output video: keep original filename, redirect to new dir
    video_filename = os.path.basename(item["video_path"])
    video_path = os.path.join(args.output_video_dir, video_filename)

    new_data.append({
        "id_index": id_index,
        "ref_img_path": ref_img_path,
        "video_path": video_path,
        "prompt": item["prompt"],
    })

os.makedirs(os.path.dirname(args.output_json), exist_ok=True)
with open(args.output_json, "w", encoding="utf-8") as f:
    json.dump(new_data, f, indent=4, ensure_ascii=False)

print(f"Generated {len(new_data)} records -> {args.output_json}")
if new_data:
    print(f"  ref_img_path sample : {new_data[0]['ref_img_path']}")
    print(f"  video_path sample   : {new_data[0]['video_path']}")
if missing:
    print(f"\nWARNING: {len(missing)} image(s) not found:")
    for p in missing[:5]:
        print(f"  {p}")
else:
    print("\nAll reference images found.")
