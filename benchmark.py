"""
Skin-analysis benchmark.

Runs one or more OpenAI models over labelled face photos and measures, per category:
  accuracy / precision / recall / F1 against YOUR labels, the "uncertain" rate,
  consistency across repeated runs, plus speed, tokens and estimated cost.

Usage:
  python benchmark.py                                    (model from .env, 1 run)
  python benchmark.py --models model-a,model-b --runs 3
  python benchmark.py --price-in 2.50 --price-out 10.00  (USD per 1M tokens, optional)

Inputs (defaults):
  dataset/original_images/dermatologist_marked/  -> test photos
  dataset/labels.csv                             -> correct answers, one row per photo
Outputs:
  results/benchmark_<date_time>/
"""

import argparse
import csv
import json
import re
import sys
from html import escape
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from skin_analysis import config
from skin_analysis.openai_client import encode_image, structured_assessment
from skin_analysis.prompts import CATEGORIES


def load_labels(path: Path) -> dict:
    labels = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            name = (row.get("filename") or "").strip()
            if not name:
                continue
            labels[name] = {}
            for c in CATEGORIES:
                v = (row.get(c) or "").strip().lower()
                if v in ("present", "yes", "1", "y"):
                    labels[name][c] = "present"
                elif v in ("not_visible", "no", "0", "n", "absent"):
                    labels[name][c] = "not_visible"
                # blank / anything else = not labelled, skipped in scoring
    return labels


def score(records: list, labels: dict) -> dict:
    """Metrics per category from all successful records of one model."""
    summary = {}
    for c in CATEGORIES:
        tp = fp = tn = fn = unc = 0
        for r in records:
            truth = labels.get(r["image"], {}).get(c)
            if truth is None:
                continue
            pred = r["result"][c]["visible_status"]
            if pred == "uncertain":
                unc += 1
            elif pred == "present" and truth == "present":
                tp += 1
            elif pred == "present":
                fp += 1
            elif truth == "not_visible":
                tn += 1
            else:
                fn += 1
        decided = tp + fp + tn + fn
        prec = tp / (tp + fp) if tp + fp else None
        rec = tp / (tp + fn) if tp + fn else None
        f1 = 2 * prec * rec / (prec + rec) if prec is not None and rec is not None and (prec + rec) else None

        # consistency: share of images where every run gave the same status
        by_image = {}
        for r in records:
            by_image.setdefault(r["image"], []).append(r["result"][c]["visible_status"])
        multi = [v for v in by_image.values() if len(v) > 1]
        consistent = sum(1 for v in multi if len(set(v)) == 1)

        summary[c] = {
            "tp": tp, "fp": fp, "tn": tn, "fn": fn, "uncertain": unc,
            "accuracy": (tp + tn) / decided if decided else None,
            "precision": prec, "recall": rec, "f1": f1,
            "uncertain_rate": unc / (decided + unc) if decided + unc else None,
            "consistency": consistent / len(multi) if multi else None,
        }
    return summary


def fmt(x):
    return f"{100 * x:5.1f}%" if x is not None else "   n/a"


def write_per_image_csv(path: Path, records: list, labels: dict) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "run"]
                   + [f"{c}_{k}" for c in CATEGORIES for k in ("truth", "model", "match")]
                   + ["image_quality"])
        for r in records:
            row = [r["image"], r["run"]]
            for c in CATEGORIES:
                truth = labels.get(r["image"], {}).get(c, "")
                pred = r["result"][c]["visible_status"]
                match = "" if not truth or pred == "uncertain" else ("YES" if truth == pred else "NO")
                row += [truth, pred, match]
            row.append(r["result"]["image_quality"])
            w.writerow(row)


def write_markdown_report(path: Path, overall: dict, models: list[str]) -> None:
    """Write a human-readable benchmark report suitable for review/sharing."""
    lines = ["# Skin Analysis Benchmark Report", "", f"Models tested: {', '.join(models)}", "",
             "Metrics: accuracy, error rate, precision, recall, F1, uncertain rate, and run consistency.", "",
             "> This is an image-classification benchmark, not clinical validation. Results depend on the labelled dataset.", ""]
    for model, data in overall.items():
        lines += [f"## {model}", "", f"- Successful calls: {data.get('ok_calls', 0)}", f"- Failed calls: {data.get('failed_calls', 0)}", f"- Average latency: {data.get('avg_seconds', 0):.2f}s", f"- Input/output tokens: {data.get('input_tokens', 0):,} / {data.get('output_tokens', 0):,}", f"- Average accuracy: {fmt(data.get('average_accuracy'))}", "", "| Category | Accuracy | Error rate | Precision | Recall | F1 | Uncertain | Consistency |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for category, m in data.get("metrics", {}).items():
            error = (1 - m['accuracy']) if m['accuracy'] is not None else None
            lines.append(f"| {category} | {fmt(m['accuracy'])} | {fmt(error)} | {fmt(m['precision'])} | {fmt(m['recall'])} | {fmt(m['f1'])} | {fmt(m['uncertain_rate'])} | {fmt(m['consistency'])} |")
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_gallery(path: Path, records: list, labels: dict, image_dir: Path) -> None:
    """Create a browser-openable per-image visual review page."""
    rows = []
    for r in records:
        image = r["image"]
        src = Path(__file__).resolve().parent / image_dir / image
        try:
            rel = __import__("os").path.relpath(src, path.parent).replace("\\", "/")
        except ValueError:
            rel = src.as_uri()
        cells = []
        boxes = []
        for c in CATEGORIES:
            truth = labels.get(image, {}).get(c, "")
            pred = r["result"][c]["visible_status"]
            match = "" if not truth or pred == "uncertain" else ("YES" if truth == pred else "NO")
            cls = "good" if match == "YES" else ("bad" if match == "NO" else "neutral")
            for region in r["result"][c].get("regions", []):
                box = region.get("box", [])
                if len(box) == 4:
                    left, top, right, bottom = [max(0, min(1, float(v))) * 100 for v in box]
                    boxes.append(f"<div class='box' style='left:{left}%;top:{top}%;width:{max(0,right-left)}%;height:{max(0,bottom-top)}%;border-color:{' #198754' if match == 'YES' else '#dc3545'}'><span>{escape(c)} · {escape(region.get('area',''))}</span></div>")
            cells.append(f"<div class='condition {cls}'><b>{escape(c)}</b><br>truth: {escape(truth or '—')}<br>model: {escape(pred)}<br>severity: {escape(r['result'][c].get('severity','—'))}<br>area: {escape(r['result'][c].get('affected_area','—'))}<br>match: {escape(match or '—')}</div>")
        rows.append(f"<article><div class='photo'><img src='{escape(rel)}' loading='lazy'>{''.join(boxes)}</div><div><h3>{escape(image)} (run {r['run']})</h3>{''.join(cells)}</div></article>")
    html = "<!doctype html><meta charset='utf-8'><title>Skin benchmark gallery</title><style>body{font:14px Arial;margin:24px;background:#f5f6f8}article{display:flex;gap:20px;background:white;padding:16px;margin:16px 0;border-radius:10px}.photo{position:relative;width:320px;height:320px}.photo img{width:100%;height:100%;object-fit:cover;border-radius:8px}.box{position:absolute;border:2px solid;box-sizing:border-box;pointer-events:none}.box span{color:#111;font-size:9px;position:absolute;top:-14px;left:-2px;white-space:nowrap;background:#ffffffe6;padding:1px}.condition{display:inline-block;vertical-align:top;width:150px;padding:8px;margin:4px;border-radius:6px;background:#eee}.good{background:#d9f7df}.bad{background:#ffd9d9}.neutral{background:#eee}h3{margin:0 0 8px}</style><h1>Skin Analysis Visual Benchmark</h1><p>Green boxes = matched labelled condition; red boxes = mismatch. Grey cards are unscored/uncertain. Boxes are approximate model estimates; small boxes indicate individual visible lesions/spots.</p>" + "".join(rows)
    path.write_text(html, encoding="utf-8")


def main():
    ap = argparse.ArgumentParser(description="Benchmark OpenAI models on skin analysis.")
    ap.add_argument("--models", help="Comma-separated model names (default: OPENAI_MODEL from .env)")
    ap.add_argument("--images", default=str(config.BENCHMARK_IMAGES_DIR))
    ap.add_argument("--labels", default=str(config.LABELS_FILE))
    ap.add_argument("--runs", type=int, default=1, help="Repeat each image N times (>=2 measures consistency)")
    ap.add_argument("--price-in", type=float, help="USD per 1M input tokens (optional)")
    ap.add_argument("--price-out", type=float, help="USD per 1M output tokens (optional)")
    ap.add_argument("--limit-per-category", type=int, help="Use at most N labelled images per condition (useful for low-cost smoke tests).")
    args = ap.parse_args()

    img_dir, label_path = Path(args.images), Path(args.labels)
    images = sorted(p for p in img_dir.glob("*") if p.suffix.lower() in config.IMAGE_EXTS) if img_dir.exists() else []
    if not images:
        sys.exit(f"No images found in {img_dir}")
    if not label_path.exists():
        sys.exit(f"Labels file not found: {label_path}")
    labels = load_labels(label_path)
    if args.limit_per_category is not None:
        if args.limit_per_category < 1:
            sys.exit("--limit-per-category must be >= 1")
        selected = set()
        for category in CATEGORIES:
            # Keep the smoke-test sample balanced: half positive and half negative.
            per_status = max(1, args.limit_per_category // 2)
            for status in ("present", "not_visible"):
                count = 0
                for p in images:
                    if labels.get(p.name, {}).get(category) == status and count < per_status:
                        selected.add(p)
                        count += 1
        images = sorted(selected)
        if not images:
            sys.exit("No labelled images matched --limit-per-category")
        print(f"Using {len(images)} images after per-category limit of {args.limit_per_category}")
    unlabelled = [p.name for p in images if p.name not in labels]
    if unlabelled:
        print(f"Warning: no labels for {', '.join(unlabelled)} (they still run, but are not scored)")

    config.require_api_key()
    models = [m.strip() for m in (args.models or config.resolve_model(None)).split(",") if m.strip()]
    # Prevent a single slow network/API request from blocking the entire benchmark.
    client = OpenAI(timeout=120.0, max_retries=1)
    out_dir = config.RESULTS_DIR / f"benchmark_{datetime.now():%Y%m%d_%H%M%S}"
    out_dir.mkdir(parents=True, exist_ok=True)

    encoded = {p.name: encode_image(p) for p in images}
    overall = {}

    for model in models:
        print(f"\n=== {model} ===")
        records, errors = [], 0
        # Model names can contain characters Windows doesn't allow in file names (e.g. ":" or "/")
        safe = re.sub(r"[^A-Za-z0-9_.-]", "_", model)
        with (out_dir / f"{safe}_raw.jsonl").open("w", encoding="utf-8") as raw:
            for p in images:
                for run in range(1, args.runs + 1):
                    print(f"  {p.name} run {run}/{args.runs} ... ", end="", flush=True)
                    try:
                        r = structured_assessment(client, model, encoded[p.name])
                        r.update(image=p.name, run=run)
                        records.append(r)
                        print(f"ok ({r['seconds']:.1f}s)")
                    except Exception as e:
                        errors += 1
                        r = {"image": p.name, "run": run, "error": str(e)}
                        print(f"ERROR: {e}")
                    raw.write(json.dumps(r) + "\n")

        if not records:
            print("  All calls failed - check the model name and API key.")
            overall[model] = {"failed_calls": errors}
            continue

        metrics = score(records, labels)
        n = len(records)
        avg_s = sum(r["seconds"] for r in records) / n
        tok_in = sum(r["input_tokens"] for r in records)
        tok_out = sum(r["output_tokens"] for r in records)
        cost = None
        if args.price_in is not None and args.price_out is not None:
            cost = tok_in / 1e6 * args.price_in + tok_out / 1e6 * args.price_out

        print(f"\n  {'category':<13}{'accuracy':>9}{'precision':>10}{'recall':>9}{'F1':>8}{'uncertain':>10}{'consistent':>11}")
        for c, m in metrics.items():
            print(f"  {c:<13}{fmt(m['accuracy']):>9}{fmt(m['precision']):>10}{fmt(m['recall']):>9}"
                  f"{fmt(m['f1']):>8}{fmt(m['uncertain_rate']):>10}{fmt(m['consistency']):>11}")
        accs = [m["accuracy"] for m in metrics.values() if m["accuracy"] is not None]
        avg_acc = sum(accs) / len(accs) if accs else None
        print(f"\n  Average accuracy: {fmt(avg_acc).strip()}")
        print(f"  Calls: {n} ok, {errors} failed | avg {avg_s:.1f}s per image")
        print(f"  Tokens: {tok_in:,} in / {tok_out:,} out"
              + (f" | est. cost ${cost:.4f} (${cost / n:.4f} per image)" if cost is not None else ""))

        overall[model] = {
            "metrics": metrics, "average_accuracy": avg_acc, "ok_calls": n, "failed_calls": errors,
            "avg_seconds": avg_s, "input_tokens": tok_in, "output_tokens": tok_out,
            "estimated_cost_usd": cost,
        }
        write_per_image_csv(out_dir / f"{safe}_per_image.csv", records, labels)
        write_gallery(out_dir / f"{safe}_gallery.html", records, labels, img_dir)

    (out_dir / "summary.json").write_text(json.dumps(overall, indent=2), encoding="utf-8")
    write_markdown_report(out_dir / "benchmark_report.md", overall, models)
    print(f"\nResults saved to {out_dir}")


if __name__ == "__main__":
    main()
