#prompts.py
"""Prompts and the structured-output schema sent to the model."""

CATEGORIES = ["acne", "wrinkles", "dark_spots", "pigmentation", "texture"]
STATUSES = ["present", "not_visible", "uncertain"]
SEVERITIES = ["none", "mild", "moderate", "severe", "uncertain"]
AREAS = ["forehead", "left_cheek", "right_cheek", "nose", "chin", "jawline", "under_left_eye", "under_right_eye", "full_face", "uncertain"]

_RULES = """
Important:
- Analyse only features that are visibly supported by the photograph.
- Do not invent lesion counts or measurements.
- Do not claim pixel-level precision.
- Do not diagnose skin cancer or any medical condition.
- If something is unclear, explicitly say uncertain.
- Do not treat model confidence as clinically validated accuracy.
"""

# Free-text report, used by analyze_skin.py
REPORT_PROMPT = """
You are assisting with a cosmetic skin-image assessment.

Assess these categories separately:
1. Acne and pimples
2. Fine lines and wrinkles
3. Dark spots and blemish marks
4. Pigmentation and freckles
5. Visible skin texture

For each category provide:
- visible_status: present, not_visible, or uncertain
- observations: what is visibly noticeable
- affected_area: approximate facial area
- confidence: low, medium, or high

Also provide:
- Overall cosmetic skin observations
- Image quality and whether it is suitable for assessment
- General cosmetic skincare suggestions
""" + _RULES

# Machine-readable answer, used by benchmark.py
BENCHMARK_PROMPT = """
You are assisting with a cosmetic skin-image assessment.

Assess each category separately:
- acne: acne and pimples
- wrinkles: fine lines and wrinkles
- dark_spots: dark spots and blemish marks
- pigmentation: pigmentation and freckles
- texture: visibly uneven / rough skin texture

For each category give visible_status (present, not_visible, or uncertain),
short observations, the approximate affected facial area, and your confidence.
Also provide detected (boolean), severity (none, mild, moderate, severe, or
uncertain), and affected_areas.
When a feature is visible, return approximate normalized regions as boxes
[left, top, right, bottom], each value from 0 to 1 relative to the image.
Use an empty regions list when not visible or uncertain.
For acne and dark_spots, create one small box per clearly visible individual
lesion/spot (up to 30), not one large box around the whole cheek. Do not draw
boxes for hair follicles, shadows, pores, or uncertain marks. For wrinkles,
use small boxes around distinct visible lines when possible.
Also rate image quality and whether it is suitable for assessment.
""" + _RULES

MULTI_IMAGE_PROMPT = """
You are a cosmetic skin-image assessment service. Review the supplied front, left,
and/or right facial photographs. Reject the input by setting suitable_for_assessment
to false if there is no human face, more than one face, poor image quality, or the
required view is unusable. Do not diagnose medical disease.

Return all requested fields. For acne, wrinkles, hyperpigmentation, dark_spots,
texture, and eye_bags, report detected, a consistent severity (none, mild,
moderate, severe, or uncertain), and affected facial regions.

When a feature is detected and visible, return normalized bounding boxes in the
"regions" field. Each box is [left, top, right, bottom] with values from 0 to 1
relative to the image dimensions.
- For wrinkles: draw small individual boxes around each distinct visible line or
  crease. Do not draw one large box around the whole face.
- For acne and dark_spots: one small box per individual visible lesion (up to 30).
- Use an empty regions list when the feature is not visible or uncertain.
- Do not draw boxes for shadows, pores, hair, or unclear marks.

Eye bags are reported separately for left and right eye. Use uncertain when
evidence is insufficient.
""" + _RULES

_category_schema = {
    "type": "object",
    "properties": {
        "visible_status": {"type": "string", "enum": STATUSES},
        "observations": {"type": "string"},
        "affected_area": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
        "detected": {"type": "boolean"},
        "severity": {"type": "string", "enum": SEVERITIES},
        "affected_areas": {"type": "array", "items": {"type": "string", "enum": AREAS}},
        "regions": {"type": "array", "maxItems": 30, "items": {"type": "object", "properties": {"area": {"type": "string", "enum": AREAS}, "box": {"type": "array", "items": {"type": "number", "minimum": 0, "maximum": 1}, "minItems": 4, "maxItems": 4}}, "required": ["area", "box"], "additionalProperties": False}},
    },
    "required": ["visible_status", "observations", "affected_area", "confidence", "detected", "severity", "affected_areas", "regions"],
    "additionalProperties": False,
}

_eye_bags_schema = {"type": "object", "properties": {"left": {"type": "string", "enum": SEVERITIES}, "right": {"type": "string", "enum": SEVERITIES}}, "required": ["left", "right"], "additionalProperties": False}

RESPONSE_SCHEMA = {
    "type": "object",
    "properties": {
        **{c: _category_schema for c in CATEGORIES},
        "image_quality": {"type": "string", "enum": ["poor", "acceptable", "good"]},
        "suitable_for_assessment": {"type": "boolean"},
        "eye_bags": _eye_bags_schema,
    },
    "required": CATEGORIES + ["image_quality", "suitable_for_assessment", "eye_bags"],
    "additionalProperties": False,
}

ANALYSIS_SCHEMA = {
    "type": "object", "properties": {
        "acne": _category_schema, "wrinkles": _category_schema,
        "hyperpigmentation": _category_schema, "dark_spots": _category_schema,
        "texture": _category_schema, "eye_bags": _eye_bags_schema,
        "image_quality": {"type": "string", "enum": ["poor", "acceptable", "good"]},
        "suitable_for_assessment": {"type": "boolean"},
        "validation_message": {"type": "string"},
    }, "required": ["acne", "wrinkles", "hyperpigmentation", "dark_spots", "texture", "eye_bags", "image_quality", "suitable_for_assessment", "validation_message"], "additionalProperties": False,
}
