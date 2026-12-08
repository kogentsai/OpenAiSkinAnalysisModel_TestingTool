"""Download ACNE04 from Hugging Face and export it for this benchmark."""

import csv
from pathlib import Path

from datasets import load_dataset


ROOT = Path(__file__).resolve().parent
IMAGE_DIR = ROOT / "dataset" / "original_images" / "dermatologist_marked"
LABELS = ROOT / "dataset" / "labels.csv"


def main() -> None:
    ds = load_dataset("Layered-Labs/ACNE04")
    split = ds["train"]
    IMAGE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, item in enumerate(split):
        image = item["image"]
        filename = Path(item.get("file_name") or f"acne04_{i:04d}.jpg").name
        if Path(filename).suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
            filename += ".jpg"
        image.convert("RGB").save(IMAGE_DIR / filename, quality=95)
        # ACNE04 supplies acne severity, not labels for the other conditions.
        rows.append({"filename": filename, "acne": "present",
                     "wrinkles": "", "dark_spots": "", "pigmentation": "", "texture": ""})
    with LABELS.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["filename", "acne", "wrinkles", "dark_spots", "pigmentation", "texture"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Exported {len(rows)} images to {IMAGE_DIR}")
    print(f"Labels written to {LABELS}")


if __name__ == "__main__":
    main()
