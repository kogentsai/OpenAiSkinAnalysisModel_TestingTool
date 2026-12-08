"""Wrinkle benchmark dashboard: OpenAI vision models vs Our Model (Derma endpoint).

Run:  python dashboard.py   ->  http://127.0.0.1:5000
Max 4 images per run. Pick the models with the checkboxes (every OpenAI model you tick = 1 API call per image).
Results are saved in results/dashboard_cache, so re-running the same image + model costs nothing.
After a run you get: model cards (lines / mask, ground truth, metrics), a summary, a comparison table and a DOCX report download.
"""
import base64, datetime, hashlib, io, json, os, time, uuid
from pathlib import Path
import requests
from docx import Document
from docx.oxml import OxmlElement
from docx.shared import Inches, Pt
from flask import Flask, request, jsonify, send_file
from dotenv import load_dotenv
from openai import OpenAI
from PIL import Image, ImageChops, ImageDraw, ImageFilter, ImageFont

load_dotenv(); app = Flask(__name__)
try: app.json.sort_keys = False   # keep the model order as selected (Flask >= 2.2 sorts A-Z by default)
except Exception: pass

# ----------------------------------------------------------------------------- settings (.env)
TIMEOUT = float(os.getenv('DASHBOARD_TIMEOUT_SECONDS', '60'))
MODELS = {x.strip(): x.strip() for x in os.getenv('DASHBOARD_MODELS', 'gpt-6.1-terra,gpt-6.1-sol,gpt-6-astra').split(',') if x.strip()}
OUR = os.getenv('OUR_MODEL_ENDPOINT', 'https://derma-app-0ad5301d466a.herokuapp.com/api/v1/predictions')
OUR_NAME = 'Our Model'
DEFAULT_ON = {x.strip() for x in os.getenv('DASHBOARD_DEFAULT_ON', 'gpt-6.1-sol,Our Model').split(',')}
GRID = os.getenv('DASHBOARD_GRID', '0') == '1'              # faint 0.1-step coordinate grid on the image sent to OpenAI
REASONING = os.getenv('DASHBOARD_REASONING', '').strip()    # '', 'low', 'medium' or 'high'
COCO_DIR = Path(os.getenv('WRINKLE_COCO_DIR', r'C:\Users\lenovo\Downloads\Wrinkle Segmentation.v1i.coco-segmentation'))
TOL = int(os.getenv('WRINKLE_TOLERANCE_PX', '6'))           # matching tolerance in pixels, measured on a 512 x 512 raster
CACHE = Path(os.getenv('DASHBOARD_CACHE_DIR', 'results/dashboard_cache')); CACHE.mkdir(parents=True, exist_ok=True)
S = 512                                                     # raster size used for metrics
PRICES = {}                                                 # optional: DASHBOARD_PRICES=gpt-6.1-sol=2.5/10,gpt-6.1-terra=1/4   (USD per 1M tokens, input/output)
for _p in os.getenv('DASHBOARD_PRICES', '').split(','):
    try: _n, _v = _p.split('='); _i, _o = _v.split('/'); PRICES[_n.strip()] = (float(_i), float(_o))
    except Exception: pass
LAST_RESULTS, LAST_MODELS = [], []

# ----------------------------------------------------------------------------- OpenAI prompt / schema (wrinkle LINES, no boxes)
LINE_AREAS = ['forehead', 'glabella', 'crows_feet', 'under_eye', 'nasolabial', 'marionette', 'cheek', 'other']
POINT = {'type': 'array', 'items': {'type': 'number', 'minimum': 0, 'maximum': 1}, 'minItems': 2, 'maxItems': 2}
SCHEMA = {'type': 'object', 'properties': {
    'detected': {'type': 'boolean'},
    'severity': {'type': 'string', 'enum': ['none', 'mild', 'moderate', 'severe', 'uncertain']},
    'regions': {'type': 'array', 'maxItems': 40, 'items': {'type': 'object', 'properties': {
        'area': {'type': 'string', 'enum': LINE_AREAS},
        'polygon': {'type': 'array', 'items': POINT, 'minItems': 2, 'maxItems': 10}},
        'required': ['area', 'polygon'], 'additionalProperties': False}}},
    'required': ['detected', 'severity', 'regions'], 'additionalProperties': False}
PROMPT = '''Assess ONLY wrinkles and fine lines on this face photo. Return strict JSON.
For every distinct, clearly visible wrinkle line add ONE entry to "regions":
- "area": forehead, glabella (between the eyebrows), crows_feet (beside the outer eye corner), under_eye, nasolabial (nose wing to mouth corner), marionette (mouth corner down to chin), cheek, or other.
- "polygon": an OPEN polyline of 3 to 8 [x,y] points that traces the wrinkle along its length, from one end of the crease to the other, lying exactly ON the visible crease.
Coordinates are normalized to the whole image: x=0 left edge, x=1 right edge, y=0 top edge, y=1 bottom edge.
Do NOT return boxes or outlines around areas, only lines along the creases.
Be thorough. Scan the face zone by zone, top to bottom, and list EVERY visible line, including faint fine lines: forehead (usually several horizontal lines), between the eyebrows, beside BOTH outer eye corners (crow's feet), under BOTH eyes, both nasolabial folds, both mouth corners / marionette lines, chin. Always check the left AND the right side of the face; do not skip a side. Only include lines you can actually see in this photo.
Do not trace shadows, eyebrows, hair, glasses, pores or lips. If no wrinkle is clearly visible, set detected=false and regions must be empty.'''
GRID_NOTE = '''
The image carries a faint yellow reference grid with a line every 0.1 and small labels along the edges (0.1 ... 0.9). Use it only to read off coordinates accurately. The grid lines are NOT wrinkles; never trace them.'''


def call_openai(model, url, client):
    t = time.perf_counter(); kw = {'reasoning': {'effort': REASONING}} if REASONING else {}
    r = client.responses.create(model=model, input=[{'role': 'user', 'content': [
        {'type': 'input_text', 'text': PROMPT + (GRID_NOTE if GRID else '')},
        {'type': 'input_image', 'image_url': url, 'detail': 'high'}]}],
        text={'format': {'type': 'json_schema', 'name': 'wrinkle_assessment', 'schema': SCHEMA, 'strict': True}}, timeout=TIMEOUT, **kw)
    d = json.loads(r.output_text); d['_seconds'] = round(time.perf_counter() - t, 2)
    u = getattr(r, 'usage', None); d['_in_tokens'] = getattr(u, 'input_tokens', None); d['_out_tokens'] = getattr(u, 'output_tokens', None)
    return d


def call_our(raw):
    t = time.perf_counter()
    r = requests.post(OUR, json={'image_base64': base64.b64encode(raw).decode(), 'client_request_id': str(uuid.uuid4())}, timeout=TIMEOUT)
    r.raise_for_status(); d = r.json()
    if isinstance(d, list): d = {'regions': d}
    d['_seconds'] = round(time.perf_counter() - t, 2); return d


def cached(raw, name, salt, fn):
    key = hashlib.sha256(raw + b'|' + name.encode() + b'|' + salt.encode()).hexdigest()[:40]; p = CACHE / (key + '.json')
    if p.exists() and not request.args.get('fresh'):
        d = json.loads(p.read_text('utf-8')); d['_cached'] = True; return d
    d = fn(); p.write_text(json.dumps(d), 'utf-8'); return d


# ----------------------------------------------------------------------------- reading model output
def wrinkle_part(o):
    """Our Model's endpoint covers acne + wrinkles + eye bags: find the wrinkles section wherever it is nested."""
    if isinstance(o, dict):
        for k, v in o.items():
            if 'wrinkle' in k.lower() and isinstance(v, (dict, list)): return {'regions': v} if isinstance(v, list) else v
        vals = list(o.values())
    elif isinstance(o, list): vals = o
    else: return None
    for v in vals:
        r = wrinkle_part(v)
        if r is not None: return r


def _pts(v):
    if not isinstance(v, list) or not v: return None
    if isinstance(v[0], (int, float)) and len(v) % 2 == 0: v = [[v[i], v[i + 1]] for i in range(0, len(v), 2)]
    try: return [[float(p['x']), float(p['y'])] if isinstance(p, dict) else [float(p[0]), float(p[1])] for p in v]
    except Exception: return None


def to_lines(d, w=None, h=None):
    """Whatever the model returned -> [{'area','pts':[[x,y],..]}] in 0-1 coordinates. Never invents lines (boxes are ignored)."""
    items = next((d[k] for k in ('regions', 'lines', 'polylines', 'wrinkles', 'segments', 'predictions', 'annotations') if isinstance(d.get(k), list)), []); out = []
    for it in items:
        if isinstance(it, dict):
            v = next((it[k] for k in ('polygon', 'polyline', 'points', 'line', 'path', 'coordinates', 'segmentation') if isinstance(it.get(k), list)), None)
            area = str(it.get('area') or it.get('label') or '')
        else: v, area = it, ''
        if v and len(v) == 1 and isinstance(v[0], list) and len(v[0]) > 2: v = v[0]
        pts = _pts(v)
        if not pts or len(pts) < 2: continue
        if max(max(p) for p in pts) > 1.5 and w and h: pts = [[p[0] / w, p[1] / h] for p in pts]
        out.append({'area': area, 'pts': [[min(max(x, 0.0), 1.0), min(max(y, 0.0), 1.0)] for x, y in pts]})
    return out


def load_mask(b64):
    """Our Model's wrinkle_mask: grayscale PNG, white = wrinkle. Returns (0/255 mask, wrinkle pixel count). Wrinkles are the minority, so an inverted mask is flipped."""
    m = Image.open(io.BytesIO(base64.b64decode(b64))).convert('L'); h = m.histogram(); lit, dark = sum(h[128:]), sum(h[:128])
    m = m.point(lambda v: 255 if v >= 128 else 0)
    if lit > dark: m = m.point(lambda v: 255 - v); lit = dark
    return m, lit


def mask_overlay(b64):
    m, lit = load_mask(b64); a = m.filter(ImageFilter.MaxFilter(3))     # thicken 1-px lines so they stay visible when the photo is small
    ov = Image.new('RGBA', m.size, (163, 255, 18, 255)); ov.putalpha(a); buf = io.BytesIO(); ov.save(buf, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(buf.getvalue()).decode(), lit


def find_image(o):
    """If an endpoint returns some other picture in its JSON, return it as a data URL so the card can show it."""
    if isinstance(o, str):
        s = o.strip()
        if s.startswith('data:image'): return s
        if len(s) > 2000 and s[:4] in ('iVBO', '/9j/'): return ('data:image/png;base64,' if s.startswith('iVBO') else 'data:image/jpeg;base64,') + s
        return None
    for v in (o.values() if isinstance(o, dict) else o if isinstance(o, list) else []):
        r = find_image(v)
        if r: return r


def slim(o):
    if isinstance(o, dict): return {k: slim(v) for k, v in o.items()}
    if isinstance(o, list): return [slim(v) for v in o[:60]] + (['...'] if len(o) > 60 else [])
    if isinstance(o, str) and len(o) > 200: return o[:60] + f'...[{len(o)} chars]'
    return o


def with_grid(raw):
    """Same photo + faint coordinate grid (every 0.1). Coordinates stay normalised to the original image."""
    im = Image.open(io.BytesIO(raw)).convert('RGB'); s = 1024 / max(im.size)
    if s != 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    w, h = im.size; ov = Image.new('RGBA', im.size, (0, 0, 0, 0)); g = ImageDraw.Draw(ov)
    try: font = ImageFont.load_default(size=16)
    except Exception: font = ImageFont.load_default()
    for i in range(1, 10):
        x = round(w * i / 10); y = round(h * i / 10); lab = f'{i / 10:.1f}'
        g.line([(x, 0), (x, h)], fill=(255, 235, 0, 70), width=1); g.line([(0, y), (w, y)], fill=(255, 235, 0, 70), width=1)
        for pos in ((x + 2, 2), (x + 2, h - 18)): g.text(pos, lab, fill=(255, 235, 0, 235), font=font)
        for pos in ((2, y + 2), (w - 30, y + 2)): g.text(pos, lab, fill=(255, 235, 0, 235), font=font)
    buf = io.BytesIO(); Image.alpha_composite(im.convert('RGBA'), ov).convert('RGB').save(buf, 'JPEG', quality=92)
    return 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()


# ----------------------------------------------------------------------------- COCO ground truth
_COCO = None


def norm_stem(n):
    n = Path(n).name
    if '.rf.' in n: return n.split('.rf.')[0].lower()                 # Roboflow: 04331_jpg.rf.<hash>.jpg -> 04331_jpg
    stem, ext = os.path.splitext(n); return f'{stem}_{ext[1:]}'.lower()  # 04331.jpg -> 04331_jpg


def coco_index():
    global _COCO
    if _COCO is None:
        by = {}
        try:
            for jf in sorted(COCO_DIR.rglob('*.json')):
                try: j = json.loads(jf.read_text('utf-8'))
                except Exception: continue
                if not isinstance(j, dict) or 'images' not in j: continue
                ims = {i['id']: i for i in j['images']}
                for i in ims.values(): by.setdefault(i['file_name'], {'w': i['width'], 'h': i['height'], 'polys': []})
                for a in j.get('annotations', []):
                    im = ims.get(a.get('image_id')); seg = a.get('segmentation')
                    if im is not None and isinstance(seg, list): by[im['file_name']]['polys'] += [p for p in seg if isinstance(p, list) and len(p) >= 6]
        except Exception as e: print('COCO load failed:', e)
        stems = {}
        for n in by: stems.setdefault(norm_stem(n), []).append(n)
        _COCO = {'by': by, 'low': {n.lower(): n for n in by}, 'stems': stems}
        print(f'COCO ground truth: {len(by)} images, {sum(len(v["polys"]) for v in by.values())} wrinkle polygons from {COCO_DIR}')
    return _COCO


def gt_for(filename):
    """Ground truth for an uploaded file name, or None when the file is not in the COCO dataset."""
    c = coco_index(); n = Path(filename or '').name
    key = n if n in c['by'] else c['low'].get(n.lower())
    if key is None:
        cands = c['stems'].get(norm_stem(n), [])
        if len(cands) == 1: key = cands[0]
    if key is None: return None
    e = c['by'][key]
    return {'file': key, 'polys': [[[p[i] / e['w'], p[i + 1] / e['h']] for i in range(0, len(p) - 1, 2)] for p in e['polys']]}


# ----------------------------------------------------------------------------- metrics (pixel based, with a small tolerance because wrinkles are thin)
def raster_polys(polys):
    img = Image.new('L', (S, S), 0); d = ImageDraw.Draw(img)
    for p in polys:
        if len(p) >= 3: d.polygon([(x * S, y * S) for x, y in p], fill=255, outline=255)
    return img


def raster_lines(lines, width=3):
    img = Image.new('L', (S, S), 0); d = ImageDraw.Draw(img)
    for l in lines: d.line([(x * S, y * S) for x, y in l['pts']], fill=255, width=width)
    return img


def dil(img, r):
    for _ in range(max(0, r)): img = img.filter(ImageFilter.MaxFilter(3))
    return img


def cnt(img): return img.histogram()[255]


def metrics(pred, gt, detected):
    p, g = cnt(pred), cnt(gt); det = bool(detected) if detected is not None else p > 0
    out = {'pred_px': p, 'gt_px': g, 'det_ok': det == (g > 0), 'precision': None, 'recall': None, 'f1': None, 'iou': None}
    if g == 0: return out
    gd, pd = dil(gt, TOL), dil(pred, TOL)
    prec = cnt(ImageChops.darker(pred, gd)) / p if p else None            # share of predicted wrinkle pixels that lie within TOL px of real wrinkle
    rec = cnt(ImageChops.darker(gt, pd)) / g                               # share of real wrinkle pixels that lie within TOL px of a predicted one
    hp, hg = dil(pred, max(1, TOL // 2)), dil(gt, max(1, TOL // 2)); u = cnt(ImageChops.lighter(hp, hg))
    out.update(precision=prec, recall=rec, f1=(2 * prec * rec / (prec + rec) if prec is not None and prec + rec > 0 else 0.0),
               iou=(cnt(ImageChops.darker(hp, hg)) / u if u else None))
    return out


def mean(xs):
    xs = [x for x in xs if x is not None]; return sum(xs) / len(xs) if xs else None


def fnum(x, nd=3): return 'N/A' if x is None else f'{x:.{nd}f}'
def pct(x): return 'N/A' if x is None else f'{x * 100:.0f}%'


def agg(model):
    rows = [r['models'][model] for r in LAST_RESULTS if model in r['models']]; ok = [m for m in rows if not m.get('error')]
    ms = [m['metrics'] for m in ok if m.get('metrics')]
    tok = [(m.get('_in_tokens') or 0) + (m.get('_out_tokens') or 0) for m in ok if m.get('_in_tokens') is not None or m.get('_out_tokens') is not None]
    cost = None
    if model in PRICES:
        pi, po = PRICES[model]; cost = mean([(m.get('_in_tokens') or 0) * pi / 1e6 + (m.get('_out_tokens') or 0) * po / 1e6 for m in ok if m.get('_in_tokens') is not None])
    return {'n': len(rows), 'ok': len(ok), 'time': mean([m['_seconds'] for m in ok if isinstance(m.get('_seconds'), (int, float))]), 'tok': mean(tok), 'cost': cost, 'ngt': len(ms),
            'precision': mean([x['precision'] for x in ms]), 'recall': mean([x['recall'] for x in ms]), 'f1': mean([x['f1'] for x in ms]), 'iou': mean([x['iou'] for x in ms]),
            'det': mean([1.0 if x['det_ok'] else 0.0 for x in ms])}


def compare(models):
    st = {m: agg(m) for m in models}
    def col(fn): return [fn(st[m]) for m in models]
    rows = [['Images ok / run', col(lambda s: f"{s['ok']} / {s['n']}")],
            ['Success rate', col(lambda s: pct(s['ok'] / s['n'] if s['n'] else None))],
            ['Avg time per image (s)', col(lambda s: fnum(s['time'], 1))],
            ['Avg tokens per image', col(lambda s: fnum(s['tok'], 0))],
            ['Est. cost per image (USD)', col(lambda s: fnum(s['cost'], 4))],
            ['Images with ground truth', col(lambda s: str(s['ngt']))],
            ['Precision', col(lambda s: fnum(s['precision']))],
            ['Recall', col(lambda s: fnum(s['recall']))],
            ['F1 score', col(lambda s: fnum(s['f1']))],
            ['IoU', col(lambda s: fnum(s['iou']))],
            ['Detection agreement', col(lambda s: pct(s['det']))]]
    return {'models': models, 'rows': rows}


def summary_text(models):
    st = {m: agg(m) for m in models}; n_img = len(LAST_RESULTS); n_gt = sum(1 for r in LAST_RESULTS if r.get('gt') is not None)
    out = [f"{n_img} image(s) were run through {len(models)} model(s): {', '.join(models)}. {n_gt} image(s) matched a COCO ground-truth file, so precision, recall, F1, IoU and detection agreement are based on those {n_gt} image(s) only."
           + ('' if n_gt else ' No uploaded file name matched the COCO dataset, so accuracy metrics are N/A; only detection, severity, speed and cost can be compared.')]
    scored = [(st[m]['f1'], m) for m in models if st[m]['f1'] is not None]
    if scored:
        bf, bm = max(scored); s = st[bm]
        out.append(f"Best accuracy: {bm} with F1 {bf:.2f} (precision {fnum(s['precision'], 2)}, recall {fnum(s['recall'], 2)}, IoU {fnum(s['iou'], 2)}).")
        others = [(f, m) for f, m in scored if m != OUR_NAME]
        if OUR_NAME in [m for _, m in scored] and others:
            of = st[OUR_NAME]['f1']; of_b, om = max(others); diff = of - of_b
            out.append(f"{OUR_NAME} F1 {of:.2f} vs best OpenAI model {om} {of_b:.2f}: {'higher' if diff > 0 else 'lower' if diff < 0 else 'equal'} by {abs(diff):.2f}.")
    timed = [(st[m]['time'], m) for m in models if st[m]['time'] is not None]
    if timed: t, m = min(timed); out.append(f"Fastest: {m} ({t:.1f} s per image on average).")
    fails = [f"{m} ({st[m]['ok']}/{st[m]['n']} ok)" for m in models if st[m]['ok'] < st[m]['n']]
    if fails: out.append('Failures: ' + ', '.join(fails) + '.')
    out.append('Treat this as indicative: only a few images were run, and the OpenAI models estimate line coordinates from the picture instead of segmenting it, so their lines are approximate.')
    return out


# ----------------------------------------------------------------------------- web routes
@app.get('/')
def home():
    cbs = ' '.join(f'<label><input type="checkbox" class="m" value="{n}"{" checked" if n in DEFAULT_ON else ""}> {n}</label>' for n in list(MODELS) + [OUR_NAME])
    return HTML.replace('__MODELS__', cbs)


@app.post('/run')
def run():
    global LAST_RESULTS, LAST_MODELS
    fs = request.files.getlist('images[]')[:4]
    sel = [m for m in request.form.getlist('models[]') if m in MODELS or m == OUR_NAME]
    if not fs: return jsonify(error='Upload at least one image'), 400
    if not sel: return jsonify(error='Select at least one model'), 400
    client = OpenAI(timeout=TIMEOUT, max_retries=0); out = []; salt = PROMPT + GRID_NOTE * GRID + f'|grid={GRID}|reasoning={REASONING}|' + json.dumps(SCHEMA, sort_keys=True)
    for f in fs:
        raw = f.read(); data = 'data:' + (f.mimetype or 'image/jpeg') + ';base64,' + base64.b64encode(raw).decode()
        try: w, h = Image.open(io.BytesIO(raw)).size
        except Exception: w = h = None
        send = data
        if GRID:
            try: send = with_grid(raw)
            except Exception: send = data
        gt = gt_for(f.filename); gtm = raster_polys(gt['polys']) if gt else None
        row = {'filename': f.filename, 'image': data, 'gt': gt['polys'] if gt else None, 'models': {},
               'gt_info': (f"ground truth: {len(gt['polys'])} wrinkle polygon(s) from COCO file {gt['file']}" if gt else 'no ground truth (this file name is not in the COCO dataset)')}
        for name in sel:
            try:
                if name == OUR_NAME: d = cached(raw, name, '', lambda: call_our(raw))
                else: d = cached(raw, name, salt, lambda n=name: call_openai(MODELS[n], send, client))
                d['_raw'] = json.dumps(slim({k: v for k, v in d.items() if k not in ('_cached', '_raw')}), indent=1)[:6000]   # what the model really returned
                ri = wm = None
                if name == OUR_NAME: ri = d.pop('resized_image', None); wm = d.pop('wrinkle_mask', None)   # real format: resized_image + wrinkle_mask + eye_bag_boxes + wrinkle_severity_score
                d['_overlay'] = find_image(d); base = (wrinkle_part(d) or d) if name == OUR_NAME else d; d['lines'] = to_lines(base, w, h)
                pm = None
                if name == OUR_NAME:
                    for k in ('detected', 'severity'):
                        if k not in d and k in base: d[k] = base[k]
                    if d['lines']: d.setdefault('detected', True)
                    if isinstance(ri, str): d['_base'] = ri if ri.startswith('data:') else 'data:image/png;base64,' + ri   # the exact picture the model saw; the mask lines up with it
                    if isinstance(wm, str):
                        try:
                            d['_maskoverlay'], d['_maskpx'] = mask_overlay(wm); d.setdefault('detected', d['_maskpx'] > 0)
                            pm = load_mask(wm)[0]; pm = pm if pm.size == (S, S) else pm.resize((S, S), Image.NEAREST)
                        except Exception as e: d['error'] = f'wrinkle mask could not be decoded: {e}'
                    if d.get('wrinkle_severity_score') is not None: d.setdefault('severity', 'score ' + str(d['wrinkle_severity_score']))   # scale not documented, shown as-is
                    if pm is None and d['lines']: pm = raster_lines(d['lines'])
                else: pm = raster_lines(d['lines'])      # an OpenAI answer with no lines is a valid "nothing found"
                if gtm is not None and pm is not None and not d.get('error'): d['metrics'] = metrics(pm, gtm, d.get('detected'))
            except Exception as e: d = {'error': f'{type(e).__name__}: {e}', 'lines': []}
            row['models'][name] = d
        out.append(row)
    LAST_RESULTS, LAST_MODELS = out, sel
    return jsonify({'rows': out, 'comparison': compare(sel), 'summary': summary_text(sel)})


# ----------------------------------------------------------------------------- DOCX report
def found(m): return f"wrinkle mask pixels: {m['_maskpx']}" if m.get('_maskpx') is not None else f"wrinkle lines: {len(m.get('lines', []))}"


def _img(url, mode='RGB'): return Image.open(io.BytesIO(base64.b64decode(url.split(',', 1)[1]))).convert(mode)


def render_overlay(row, m):
    """The photo with the model's lines / mask (green) and, when the file is in COCO, the ground truth (red)."""
    base = _img(m.get('_base') or row['image']); sc = 640 / max(base.size)
    if sc < 1: base = base.resize((round(base.width * sc), round(base.height * sc)), Image.LANCZOS)
    W, H = base.size; lay = Image.new('RGBA', base.size, (0, 0, 0, 0)); d = ImageDraw.Draw(lay)
    for p in row.get('gt') or []:
        if len(p) >= 3: d.polygon([(x * W, y * H) for x, y in p], fill=(255, 0, 60, 120), outline=(255, 0, 60, 255))
    if m.get('_maskoverlay'): lay = Image.alpha_composite(lay, _img(m['_maskoverlay'], 'RGBA').resize(base.size, Image.NEAREST)); d = ImageDraw.Draw(lay)
    for l in m.get('lines', []): d.line([(x * W, y * H) for x, y in l['pts']], fill=(163, 255, 18, 255), width=3)
    buf = io.BytesIO(); Image.alpha_composite(base.convert('RGBA'), lay).convert('RGB').save(buf, 'JPEG', quality=88); buf.seek(0); return buf


def facts(m, row):
    tok = (m.get('_in_tokens') or 0) + (m.get('_out_tokens') or 0)
    L = [f"Detected: {m.get('detected', 'N/A')}", f"Severity: {m.get('severity', 'N/A')}", found(m).capitalize(),
         f"Time: {m['_seconds']} s" + (' (saved result)' if m.get('_cached') else '') if m.get('_seconds') is not None else 'Time: N/A']
    if tok: L.append(f'Tokens: {tok}')
    if m.get('error'): L.append('ERROR: ' + str(m['error'])[:300])
    M = m.get('metrics')
    if M: L += [f"Precision: {fnum(M['precision'])}", f"Recall: {fnum(M['recall'])}", f"F1: {fnum(M['f1'])}", f"IoU: {fnum(M['iou'])}", f"Detection agrees with ground truth: {'yes' if M['det_ok'] else 'no'}"]
    else: L.append('Metrics: N/A (' + ('model error' if m.get('error') else 'no ground truth for this file' if row.get('gt') is None else 'no coordinates returned') + ')')
    return L


def build_report(models):
    doc = Document(); doc.add_heading('Wrinkle Detection Benchmark', 0)
    doc.add_paragraph(f"Generated {datetime.datetime.now():%Y-%m-%d %H:%M} | {len(LAST_RESULTS)} image(s) | models: {', '.join(models)}")
    doc.add_heading('Summary', 1)
    for t in summary_text(models): doc.add_paragraph(t)
    doc.add_heading('Results by model', 1)
    doc.add_paragraph('Green = model prediction (lines or mask). Red = COCO ground truth, shown only when the uploaded file name exists in the dataset.')
    for model in models:
        doc.add_heading(model, 2)
        for row in LAST_RESULTS:
            m = row['models'].get(model)
            if m is None: continue
            fp = doc.add_paragraph(row['filename']); fp.runs[0].bold = True; fp.paragraph_format.keep_with_next = True
            t = doc.add_table(rows=1, cols=2); left, right = t.rows[0].cells; left.width = Inches(3.1); right.width = Inches(3.4)
            try: left.paragraphs[0].add_run().add_picture(render_overlay(row, m), width=Inches(2.9))
            except Exception as e: left.text = f'(image could not be drawn: {e})'
            for i, line in enumerate(facts(m, row)):
                p = right.paragraphs[0] if i == 0 else right.add_paragraph(); p.paragraph_format.space_after = Pt(1); r = p.add_run(line); r.font.size = Pt(10)
            t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))      # keep the picture and its numbers on the same page
            doc.add_paragraph()
    doc.add_page_break(); doc.add_heading('Model comparison', 1)
    c = compare(models); t = doc.add_table(rows=1, cols=1 + len(models)); t.style = 'Table Grid'
    for cell, text in zip(t.rows[0].cells, ['Metric'] + models): cell.text = text; cell.paragraphs[0].runs[0].bold = True
    for label, vals in c['rows']:
        cells = t.add_row().cells; cells[0].text = label
        for cell, v in zip(cells[1:], vals): cell.text = v
    doc.add_heading('How the metrics are calculated', 1)
    for t_ in [f'Ground truth: wrinkle polygons from the COCO Wrinkle Segmentation dataset, matched to the uploaded file by file name. Files that are not in the dataset have no ground truth, so their accuracy metrics are N/A.',
               f'Predictions are drawn on a {S} x {S} grid (OpenAI polylines 3 px wide; Our Model uses its own wrinkle mask, assumed to cover the whole image). Because wrinkles are only a few pixels thin, a match tolerance of {TOL} px is used.',
               'Precision: share of predicted wrinkle pixels that lie within the tolerance of a ground-truth wrinkle. Recall: share of ground-truth wrinkle pixels that lie within the tolerance of a predicted wrinkle. F1: harmonic mean of the two.',
               f'IoU: overlap of prediction and ground truth after both are thickened by {max(1, TOL // 2)} px. Detection agreement: share of images where the model\'s detected flag matches whether the ground truth contains wrinkles.',
               'Scores are averaged per image. Precision is averaged only over images where the model drew something. A model that draws nothing gets recall 0 and F1 0 on that image.',
               'Tokens and cost apply to the OpenAI models only (cost needs DASHBOARD_PRICES in .env). Our Model is an own endpoint with no token usage. Severity is a word (none/mild/moderate/severe) for OpenAI but a numeric score for Our Model, so the two are not directly comparable.']:
        doc.add_paragraph(t_)
    buf = io.BytesIO(); doc.save(buf); buf.seek(0); return buf


DOCX = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'


@app.get('/download-report')
def download_combined_report():
    if not LAST_RESULTS: return ('No completed benchmark run yet', 404)
    return send_file(build_report(LAST_MODELS), mimetype=DOCX, as_attachment=True, download_name='wrinkle_benchmark_all_models.docx')


@app.get('/download-report/<path:model>')
def download_model_report(model):
    if not LAST_RESULTS: return ('No completed benchmark run yet', 404)
    return send_file(build_report([model]), mimetype=DOCX, as_attachment=True, download_name=f"wrinkle_{model.replace(' ', '_')}_report.docx")


# ----------------------------------------------------------------------------- page
HTML = '''<!doctype html><meta charset="utf-8"><title>Wrinkle Benchmark</title><style>
body{font:14px Arial;background:#f5f9ff;color:#123;padding:24px}
.bar,.card{background:#fff;border:1px solid #d8e7fb;border-radius:12px;padding:14px;margin:10px 0}
.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.photo{position:relative;line-height:0}.photo img{width:100%;display:block}
.photo svg,.photo img.mk{position:absolute;left:0;top:0;width:100%;height:100%}
polyline,polygon{vector-effect:non-scaling-stroke}polyline{fill:none;stroke-linecap:round;stroke-linejoin:round}
.bg{stroke:rgba(0,0,0,.55);stroke-width:4}.fg{stroke:#a3ff12;stroke-width:2}
.gt{fill:rgba(255,0,60,.45);stroke:#ff003c;stroke-width:1;display:none}#o.showgt .gt{display:inline}
.ovr{width:100%;display:block}pre{font-size:11px;white-space:pre-wrap;max-height:220px;overflow:auto;background:#f3f6fa;padding:6px}
.metrics{background:#eef6ff;padding:8px;margin-top:8px}.err{color:#b91c1c;word-break:break-word}
.cmp{border-collapse:collapse}.cmp td,.cmp th{border:1px solid #d8e7fb;padding:6px 12px;text-align:left}.cmp th{background:#eef6ff}
label{margin-right:12px;white-space:nowrap}button,.btn{padding:10px 20px;background:#0868e8;color:#fff;border:0;border-radius:8px}
.btn{background:#0f9d58;text-decoration:none;margin-left:10px;display:none}
@media(max-width:900px){.grid{grid-template-columns:repeat(2,1fr)}}</style>
<h1>Wrinkle Benchmark</h1><p>Green = the model's actual lines / mask (nothing is drawn unless the model returned it). Red = COCO ground truth, when the file name is in the dataset. Re-running the same image + model uses the saved result (no API cost).</p>
<div class="bar"><input id="f" type="file" accept="image/*" multiple><button onclick="go()">Run Benchmark</button><span id="s"></span><a id="dl" class="btn" href="/download-report">Download report (DOCX)</a>
<div style="margin-top:10px">Models: __MODELS__</div>
<div style="margin-top:8px"><label><input type="checkbox" checked onchange="o.classList.toggle('showgt',this.checked)"> Show ground truth (red)</label></div></div>
<div id="o" class="showgt"></div><div id="sum"></div>
<script>
const esc=t=>String(t).replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c]));
const f2=n=>n==null?'N/A':n.toFixed(2);
const pts=p=>p.map(q=>q[0].toFixed(4)+','+q[1].toFixed(4)).join(' ');
function card(x,n,v){
 const L=v.lines||[],M=v.metrics;
 const gt=(x.gt||[]).map(p=>`<polygon class="gt" points="${pts(p)}"/>`).join('');
 const svg=L.map(l=>`<polyline class="bg" points="${pts(l.pts)}"/><polyline class="fg" points="${pts(l.pts)}"/>`).join('');
 const mt=M?`P ${f2(M.precision)} | R ${f2(M.recall)} | F1 ${f2(M.f1)} | IoU ${f2(M.iou)}`:(x.gt?'Metrics: N/A':'Metrics: N/A (no ground truth for this file)');
 return `<div class="card"><b>${esc(n)}</b>${v._cached?' <small>(saved result)</small>':''}<div class="photo"><img src="${v._base||x.image}">${v._maskoverlay?`<img class="mk" src="${v._maskoverlay}">`:''}<svg viewBox="0 0 1 1" preserveAspectRatio="none">${gt}${svg}</svg></div><p>Detected: ${v.detected??'N/A'}<br>Severity: ${v.severity||'N/A'}</p>${v.error?`<p class="err">${esc(v.error)}</p>`:''}<div class="metrics">Time: ${v._seconds!=null?v._seconds+'s':'N/A'}<br>${v._maskpx!=null?'Wrinkle mask pixels: '+v._maskpx:'Lines: '+L.length}<br>${mt}</div>${v._overlay?`<p><small>Image returned by the model:</small></p><img class="ovr" src="${v._overlay}">`:''}${v._raw?`<details><summary><small>raw response</small></summary><pre>${esc(v._raw)}</pre></details>`:''}</div>`}
async function go(){
 const fs=[...f.files].slice(0,4),ms=[...document.querySelectorAll('.m:checked')].map(x=>x.value);
 if(!fs.length||!ms.length){s.textContent=' Pick image(s) and at least one model';return}
 const d=new FormData();fs.forEach(x=>d.append('images[]',x));ms.forEach(m=>d.append('models[]',m));
 s.textContent=' Running...';dl.style.display='none';
 let r,a;try{r=await fetch('/run'+location.search,{method:'POST',body:d});a=await r.json()}catch(e){s.textContent=' Failed: '+e;return}
 if(!r.ok){s.textContent=' '+(a.error||'Error');return}
 s.textContent=' Complete';dl.style.display='inline-block';
 o.innerHTML=a.rows.map(x=>`<h3>${esc(x.filename)} <small>(${esc(x.gt_info)})</small></h3><div class="grid">${Object.entries(x.models).map(([n,v])=>card(x,n,v)).join('')}</div>`).join('');
 const c=a.comparison;
 sum.innerHTML=`<div class="bar"><h2>Summary</h2>${a.summary.map(t=>`<p>${esc(t)}</p>`).join('')}<h2>Model comparison</h2><table class="cmp"><tr><th>Metric</th>${c.models.map(m=>`<th>${esc(m)}</th>`).join('')}</tr>${c.rows.map(w=>`<tr><td>${esc(w[0])}</td>${w[1].map(v=>`<td>${esc(v)}</td>`).join('')}</tr>`).join('')}</table></div>`}
</script>'''
if __name__ == '__main__': app.run(host='127.0.0.1', port=5000, debug=False)
