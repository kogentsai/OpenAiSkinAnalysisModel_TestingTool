
"""
Analyse a single face photo and generate a readable skin analysis report.

Usage:
    python analyze_skin.py
    python analyze_skin.py dataset/original_images/boy_001.jpg
    python analyze_skin.py dataset/original_images/boy_001.jpg --model gpt-6.1-sol
"""

import argparse
import re
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI

from skin_analysis import config
from skin_analysis.openai_client import encode_image, structured_multi_image_analysis


# Load API key and model settings from .env
load_dotenv()


def main():
    # --------------------------------------------------
    # STEP 1: Read command-line arguments
    # --------------------------------------------------

    parser = argparse.ArgumentParser(
        description="Single-image skin analysis using OpenAI."
    )

    parser.add_argument(
        "images",
        nargs="+",
        default=[str(config.SAMPLE_IMAGE)],
        help="Front image followed optionally by left and right images."
    )

    parser.add_argument(
        "--model",
        help="OpenAI model name. Overrides OPENAI_MODEL in .env."
    )

    args = parser.parse_args()

    # --------------------------------------------------
    # STEP 2: Validate image
    # --------------------------------------------------

    image_paths = [Path(p) for p in args.images]
    missing = [str(p) for p in image_paths if not p.exists()]
    if missing:
        raise SystemExit(f"Error: Image not found: {', '.join(missing)}")

    # --------------------------------------------------
    # STEP 3: Validate API key and resolve model
    # --------------------------------------------------

    config.require_api_key()

    model = config.resolve_model(args.model)

    # --------------------------------------------------
    # STEP 4: Send image to OpenAI for analysis
    # --------------------------------------------------

    print("\n========== SKIN ANALYSIS ==========")
    print(f"Images: {', '.join(p.name for p in image_paths)}")
    print(f"Model: {model}")
    print("Sending image to OpenAI...\n")

    client = OpenAI()

    result = structured_multi_image_analysis(client, model, [encode_image(p) for p in image_paths])

    # --------------------------------------------------
    # STEP 5: Display analysis report
    # --------------------------------------------------

    print("\n========== SKIN ANALYSIS REPORT ==========\n")
    import json
    print(json.dumps(result, indent=2))
    print("\n==========================================")

    # --------------------------------------------------
    # STEP 6: Save report
    # --------------------------------------------------

    output_dir = config.RESULTS_DIR / "reports"
    output_dir.mkdir(parents=True, exist_ok=True)

    safe_model_name = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        model
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    output_file = output_dir / f"{timestamp}_{safe_model_name}_analysis.json"

    output_file.write_text(
        json.dumps({"model": model, "images": [str(p) for p in image_paths], "analysis": result}, indent=2),
        encoding="utf-8"
    )

    print(f"\nReport saved successfully:")
    print(output_file)


if __name__ == "__main__":
    main()
