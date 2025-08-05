import os
import shutil
import pandas as pd
import json
from pathlib import Path

# Klasör yolları
ROOT_DIR = Path("/Users/sabitboyoglu/Desktop/trex_digital_Ai/Bottle_Derector.1.1")
CSV_PATH = ROOT_DIR / "veri/labels/ss.csv"
JSON_PATH = ROOT_DIR / "veri/labels/s.json"
IMAGE_DIR = ROOT_DIR / "veri/images"
SPLIT_DIR = ROOT_DIR / "splits"
OUT_IMAGE_DIR = SPLIT_DIR / "images"
OUT_LABEL_DIR = SPLIT_DIR / "labels"

OUT_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
OUT_LABEL_DIR.mkdir(parents=True, exist_ok=True)

# Etiket isimleri ve ID'leri
label_map = {
    "sise": 0,
    "ters_sise": 1,
    "kapaklı_sise": 2,
    "yatay_sise": 3,
    "bos": 4
}

# CSV verisini oku
csv_df = pd.read_csv(CSV_PATH)

# JSON verisini oku (VIA formatı)
with open(JSON_PATH, "r") as f:
    raw_json = json.load(f)

json_records = []
for image_name, content in raw_json.items():
    regions = content.get("regions", {})
    img_w = content.get("image_width", 640)
    img_h = content.get("image_height", 512)

    for region in regions.values():
        shape = region.get("shape_attributes", {})
        attrs = region.get("region_attributes", {})
        # JSON etiketi okuma kısmı
        label = attrs.get("label", "").lower().strip()
        if label not in label_map:
            print(f"Atlanan JSON label: '{label}' - image: {image_name}")
            continue

        if shape.get("name") == "polygon":
            x_points = shape.get("all_points_x", [])
            y_points = shape.get("all_points_y", [])
            if not x_points or not y_points or len(x_points) != len(y_points):
                continue
            norm_coords = []
            for x, y in zip(x_points, y_points):
                nx = x / img_w
                ny = y / img_h
                norm_coords.extend([f"{nx:.6f}", f"{ny:.6f}"])

            json_records.append({
                "label_name": label,
                "polygon": norm_coords,
                "image_name": image_name
            })

        elif shape.get("name") == "rect":
            x = shape.get("x", 0)
            y = shape.get("y", 0)
            width = shape.get("width", 1)
            height = shape.get("height", 1)

            x1, y1 = x / img_w, y / img_h
            x2, y2 = (x + width) / img_w, y / img_h
            x3, y3 = (x + width) / img_w, (y + height) / img_h
            x4, y4 = x / img_w, (y + height) / img_h

            norm_coords = [f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}",
                           f"{x3:.6f}", f"{y3:.6f}", f"{x4:.6f}", f"{y4:.6f}"]

            json_records.append({
                "label_name": label,
                "polygon": norm_coords,
                "image_name": image_name
            })

json_df = pd.DataFrame(json_records)

# CSV verisini normalize edip çokgene çevir
csv_poly = []
for _, row in csv_df.iterrows():
    # CSV etiketi okuma kısmı
    label = str(row["label_name"]).lower().strip()
    if label not in label_map:
        print(f"Atlanan CSV label: '{label}' - image: {row['image_name']}")
        continue
    img_w = row["image_width"]
    img_h = row["image_height"]
    x = row["bbox_x"]
    y = row["bbox_y"]
    w = row["bbox_width"]
    h = row["bbox_height"]

    x1, y1 = x / img_w, y / img_h
    x2, y2 = (x + w) / img_w, y / img_h
    x3, y3 = (x + w) / img_w, (y + h) / img_h
    x4, y4 = x / img_w, (y + h) / img_h

    norm_coords = [f"{x1:.6f}", f"{y1:.6f}", f"{x2:.6f}", f"{y2:.6f}",
                   f"{x3:.6f}", f"{y3:.6f}", f"{x4:.6f}", f"{y4:.6f}"]

    csv_poly.append({
        "label_name": label,
        "polygon": norm_coords,
        "image_name": row["image_name"]
    })

csv_df_poly = pd.DataFrame(csv_poly)

# Birleştir
all_df = pd.concat([csv_df_poly, json_df], ignore_index=True)

# Her görsel için .txt etiket dosyası oluştur
for image_name in all_df["image_name"].unique():
    image_path = IMAGE_DIR / image_name
    label_path = OUT_LABEL_DIR / image_name.replace(".png", ".txt")

    if not image_path.exists():
        continue

    bboxes = all_df[all_df["image_name"] == image_name]
    lines = []

    for _, row in bboxes.iterrows():
        class_id = label_map.get(row["label_name"])
        if class_id is None:
            continue
        print(f"Bulundu: {row['label_name']} (class_id={class_id}) - {image_name}")
        coords = row["polygon"]
        line = f"{class_id} " + " ".join(coords)
        lines.append(line)

    with open(label_path, "w") as f:
        f.write("\n".join(lines))

    shutil.copy(image_path, OUT_IMAGE_DIR / image_name)

print("✅ Polygon + dikdörtgen veriler başarıyla hazırlandı.")