#openai_client.py

"""Calls to the OpenAI Responses API."""

import base64
import json
import mimetypes
import time
from pathlib import Path

from openai import OpenAI

from .prompts import BENCHMARK_PROMPT, REPORT_PROMPT, RESPONSE_SCHEMA, ANALYSIS_SCHEMA, MULTI_IMAGE_PROMPT


def encode_image(path: Path) -> str:
    """Return the image as a base64 data URL."""
    mime, _ = mimetypes.guess_type(str(path))
    data = base64.b64encode(Path(path).read_bytes()).decode("utf-8")
    return f"data:{mime or 'image/jpeg'};base64,{data}"


def _input(prompt: str, image_url: str) -> list:
    return [{
        "role": "user",
        "content": [
            {"type": "input_text", "text": prompt},
            {"type": "input_image", "image_url": image_url, "detail": "auto"},
        ],
    }]


def _usage(resp) -> dict:
    usage = getattr(resp, "usage", None)
    return {
        "input_tokens": getattr(usage, "input_tokens", 0) or 0,
        "output_tokens": getattr(usage, "output_tokens", 0) or 0,
    }


def free_text_report(client: OpenAI, model: str, image_url: str) -> str:
    """Readable skin report (used by analyze_skin.py)."""
    resp = client.responses.create(model=model, input=_input(REPORT_PROMPT, image_url))
    return resp.output_text


def structured_assessment(client: OpenAI, model: str, image_url: str) -> dict:
    """JSON assessment that can be scored (used by benchmark.py)."""
    start = time.perf_counter()
    resp = client.responses.create(
        model=model,
        input=_input(BENCHMARK_PROMPT, image_url),
        text={"format": {
            "type": "json_schema",
            "name": "skin_assessment",
            "schema": RESPONSE_SCHEMA,
            "strict": True,
        }},
    )
    return {
        "result": json.loads(resp.output_text),
        "seconds": time.perf_counter() - start,
        **_usage(resp),
    }


def structured_multi_image_analysis(client: OpenAI, model: str, image_urls: list[str]) -> dict:
    """Validate and assess one or more labelled facial views as strict JSON."""
    content = [{"type": "input_text", "text": MULTI_IMAGE_PROMPT}]
    for i, url in enumerate(image_urls):
        content.append({"type": "input_text", "text": f"View {i + 1}:"})
        content.append({"type": "input_image", "image_url": url, "detail": "high"})
    resp = client.responses.create(model=model, input=[{"role": "user", "content": content}], text={"format": {"type": "json_schema", "name": "skin_analysis", "schema": ANALYSIS_SCHEMA, "strict": True}})
    return json.loads(resp.output_text)
