import json
import os

ROOT = "/home/zdmaogroup/liuzhike/ACM-MM/Stand-In"
IMAGES_DIR = os.path.join(ROOT, "dataset/IPVG2026-Test-Track1/images")
OUTPUT_VIDEO_DIR = os.path.join(ROOT, "dataset/IPVG2026-Test-Track1-standin-outputs")
INPUT_JSON = os.path.join(ROOT, "dataset/IPVG2026-Test-Track1/eval.json")
OUTPUT_JSON = os.path.join(ROOT, "dataset/IPVG2026-Test-Track1-standin.json")

with open(INPUT_JSON, "r", encoding="utf-8") as f:
    data = json.load(f)

new_data = []
for item in data:
    id_index = item["id_index"]
    ref_img_path = os.path.join(IMAGES_DIR, id_index, "image.png")
    video_filename = os.path.basename(item["video_path"])
    video_path = os.path.join(OUTPUT_VIDEO_DIR, video_filename)
    new_data.append({
        "id_index": id_index,
        "ref_img_path": ref_img_path,
        "video_path": video_path,
        "prompt": item["prompt"],
    })

os.makedirs(os.path.dirname(OUTPUT_JSON), exist_ok=True)
with open(OUTPUT_JSON, "w", encoding="utf-8") as f:
    json.dump(new_data, f, indent=4, ensure_ascii=False)

print(f"Generated {len(new_data)} records -> {OUTPUT_JSON}")
print(f"Sample ref_img_path : {new_data[0]['ref_img_path']}")
print(f"Sample video_path   : {new_data[0]['video_path']}")
