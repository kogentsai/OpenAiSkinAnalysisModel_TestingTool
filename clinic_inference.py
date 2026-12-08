"""Run unlabelled clinic images through the vision model and create a visual HTML report."""
import argparse, html, json, os
from datetime import datetime
from pathlib import Path
from dotenv import load_dotenv
from openai import OpenAI
from skin_analysis import config
from skin_analysis.openai_client import encode_image, structured_assessment

load_dotenv()

def main():
    ap = argparse.ArgumentParser(description="Analyse unlabelled clinic images.")
    ap.add_argument("images", help="Clinic image directory")
    ap.add_argument("--model", help="Overrides OPENAI_MODEL")
    ap.add_argument("--limit", type=int, default=0, help="Optional max images (0 = all)")
    args = ap.parse_args()
    folder = Path(args.images)
    images = sorted(p for p in folder.rglob("*") if p.suffix.lower() in config.IMAGE_EXTS)
    if args.limit:
        images = images[:args.limit]
    if not images:
        raise SystemExit(f"No images found in {folder}")
    config.require_api_key()
    model = config.resolve_model(args.model)
    client = OpenAI(timeout=120.0, max_retries=1)
    out = config.RESULTS_DIR / f"clinic_{datetime.now():%Y%m%d_%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    records = []
    with (out / "raw.jsonl").open("w", encoding="utf-8") as raw:
        for i, image in enumerate(images, 1):
            print(f"{image.name} {i}/{len(images)} ... ", end="", flush=True)
            try:
                result_data = structured_assessment(client, model, encode_image(image))
                result = result_data["result"]
                print("RAW RESULT:", json.dumps(result, indent=2))  # debug
                record = {"image": str(image), "result": result}
                print("ok")
            except Exception as exc:
                record = {"image": str(image), "error": str(exc)}  # ✅ fixed
                print(f"ERROR: {exc}")
            records.append(record)
            raw.write(json.dumps(record, ensure_ascii=False) + "\n")

    rows = []
    for r in records:
        if "result" not in r:
            continue
        result = r["result"]
        img = Path(r["image"])
        src = str(Path(os.path.relpath(img.resolve(), out))).replace("\\", "/")
        cards = []
        boxes = []
        for category in ("wrinkles",):
            item = result.get(category, {})
            cards.append(
                f"<div class='card'><b>{category}</b><br>"
                f"detected: {html.escape(str(item.get('detected', '—')))}<br>"
                f"severity: {html.escape(str(item.get('severity', '—')))}<br>"
                f"area: {html.escape(str(item.get('affected_area', '—')))}<br>"
                f"confidence: {html.escape(str(item.get('confidence', '—')))}</div>"
            )
            for region in item.get("regions", []):
                box = region.get("box", [])
                if len(box) == 4:
                    l, t, rr, b = [max(0, min(1, float(x))) * 100 for x in box]
                    boxes.append(
                        f"<div class='box' style='left:{l}%;top:{t}%;width:{max(0,rr-l)}%;height:{max(0,b-t)}%'>"
                        f"<span>{html.escape(category)} · {html.escape(str(region.get('area', '')))}</span></div>"
                    )
        bags = result.get("eye_bags", {})
        cards.append(
            f"<div class='card'><b>eye_bags</b><br>"
            f"left: {html.escape(str(bags.get('left', '—')))}<br>"
            f"right: {html.escape(str(bags.get('right', '—')))}</div>"
        )
        rows.append(
            f"<article><div class='photo'><img src='{html.escape(src)}'>{''.join(boxes)}</div>"
            f"<div><h2>{html.escape(img.name)}</h2>{''.join(cards)}"
            f"<p>quality: {html.escape(str(result.get('image_quality', '—')))} | "
            f"suitable: {html.escape(str(result.get('suitable_for_assessment', '—')))}</p></div></article>"
        )

    page = (
        "<!doctype html><meta charset='utf-8'><title>Clinic Skin Analysis</title>"
        "<style>body{font:14px Arial;background:#f4f6f8;margin:24px}"
        "article{display:flex;gap:20px;background:#fff;padding:16px;margin:16px 0;border-radius:10px}"
        ".photo{position:relative;width:360px;height:360px}"
        ".photo img{width:100%;height:100%;object-fit:cover;border-radius:8px}"
        ".box{position:absolute;border:2px solid #dc3545;box-sizing:border-box}"
        ".box span{position:absolute;top:-15px;left:0;background:#ffffffe6;font-size:10px;white-space:nowrap}"
        ".card{display:inline-block;vertical-align:top;width:145px;padding:8px;margin:4px;background:#eef1f4;border-radius:6px}"
        "h2{margin-top:0}</style>"
        "<h1>Wrinkle Analysis</h1>"
        "<p>Boxes are approximate model estimates.</p>"
        + "".join(rows)
    )
    (out / "clinic_gallery.html").write_text(page, encoding="utf-8")
    (out / "summary.json").write_text(
        json.dumps({"model": model, "images": len(images), "output": str(out)}, indent=2), encoding="utf-8"
    )
    print(f"\nResults saved to {out}")

if __name__ == "__main__":
    main()