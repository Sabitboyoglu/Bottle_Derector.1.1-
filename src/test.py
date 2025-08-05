import os
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

ROOT_DIR = "/Users/sabitboyoglu/Desktop/trex_digital_Ai/Bottle_Derector.1.1"
LABELS_DIR = os.path.join(ROOT_DIR, "splits/labels")
IMAGES_DIR = os.path.join(ROOT_DIR, "splits/images")

label_map_inv = {
    0: "sise",
    1: "ters_sise",
    2: "kapaklı_sise",
    3: "yatay_sise",
    4: "bos"
}

color_map = {
    0: "lime",     # sise
    1: "orange",   # ters_sise
    2: "blue",     # kapaklı_sise
    3: "yellow",   # yatay_sise
    4: "red"       # bos
}

def draw_boxes(image_path, label_path):
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)

    try:
        font = ImageFont.truetype("arial.ttf", 28)  # Daha büyük font
    except:
        font = ImageFont.load_default()

    with open(label_path, "r") as f:
        lines = f.readlines()

    width, height = image.size

    for line in lines:
        parts = line.strip().split()
        if len(parts) < 9:
            continue

        class_id = int(parts[0])
        coords = list(map(float, parts[1:9]))

        box_coords = [(coords[i] * width, coords[i + 1] * height) for i in range(0, 8, 2)]

        x_coords = [x for x, y in box_coords]
        y_coords = [y for x, y in box_coords]
        xmin, xmax = min(x_coords), max(x_coords)
        ymin, ymax = min(y_coords), max(y_coords)

        box_color = color_map.get(class_id, "red")

        # Kutu çizimi (kalınlık 3)
        draw.rectangle([xmin, ymin, xmax, ymax], outline=box_color, width=3)

        # Label yazısı
        label_text = f"{class_id} ({label_map_inv[class_id]})"
        bbox = draw.textbbox((0, 0), label_text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        padding = 4
        text_bg = [xmin, ymin - text_height - padding*2, xmin + text_width + padding*2, ymin]
        draw.rectangle(text_bg, fill="black")

        draw.text((xmin + padding, ymin - text_height - padding), label_text, fill="white", font=font)

    return image

def count_labels(label_path):
    counts = {}
    with open(label_path, "r") as f:
        lines = f.readlines()
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 1:
            continue
        class_id = int(parts[0])
        counts[class_id] = counts.get(class_id, 0) + 1
    return counts

def main():
    label_files = sorted([f for f in os.listdir(LABELS_DIR) if f.endswith(".txt")])
    images_to_show = []

    for label_file in label_files:
        label_path = os.path.join(LABELS_DIR, label_file)
        image_file = label_file.replace(".txt", ".png")
        image_path = os.path.join(IMAGES_DIR, image_file)

        if not os.path.exists(image_path):
            print(f"Görsel bulunamadı: {image_file}")
            continue

        print(f"Görselleştiriliyor: {image_file}")
        annotated_image = draw_boxes(image_path, label_path)

        label_counts = count_labels(label_path)
        summary_parts = []
        for class_id, count in sorted(label_counts.items()):
            class_name = label_map_inv.get(class_id, str(class_id))
            summary_parts.append(f"{class_name}: {count}")
        summary_str = ", ".join(summary_parts)
        image_title = f"{image_file} ({summary_str})"

        images_to_show.append((image_title, annotated_image))

        if len(images_to_show) == 6:
            fig, axes = plt.subplots(2, 3, figsize=(15, 10))
            axes = axes.flatten()
            for ax, (img_name, img) in zip(axes, images_to_show):
                ax.imshow(img)
                ax.set_title(img_name)
                ax.axis('off')
            plt.tight_layout()
            plt.show()
            images_to_show = []

    if images_to_show:
        n = len(images_to_show)
        rows, cols = 2, 3
        fig, axes = plt.subplots(rows, cols, figsize=(15, 10))
        axes = axes.flatten()
        for i in range(rows * cols):
            ax = axes[i]
            if i < n:
                img_name, img = images_to_show[i]
                ax.imshow(img)
                ax.set_title(img_name)
            ax.axis('off')
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main()