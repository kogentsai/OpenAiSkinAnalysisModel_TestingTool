# Skin Analysis Model Test

Scripts for testing how well OpenAI vision models assess skin from face photos,
before deciding whether to pay for them.

## Folder structure

```
skin-analysis-test/
├── analyze_skin.py              # One photo -> readable skin report
├── benchmark.py                 # Many labelled photos -> accuracy scores
├── skin_analysis/               # Shared code
│   ├── config.py                #   paths + settings from .env
│   ├── prompts.py               #   prompts and JSON schema sent to the model
│   └── openai_client.py         #   OpenAI API calls
├── dataset/
│   ├── original_images/
│   │   └── dermatologist_marked/  # benchmark photos go here
│   ├── samples/                 # face.jpg for quick single-photo tests
│   └── labels.csv               # correct answers for each benchmark photo
├── results/                     # all output (reports + benchmark runs)
├── .env.example                 # copy to .env and add your key
└── requirements.txt
```

## Setup (once)

```powershell
cd C:\Users\lenovo\skin-analysis-test
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then open .env and fill in the key + model name
```

To see which models your key can use:

```powershell
python -c "from openai import OpenAI; from skin_analysis import config; [print(m.id) for m in OpenAI().models.list()]"
```

## Quick test: one photo

Put a photo at `dataset/samples/face.jpg` (or pass any path):

```powershell
python analyze_skin.py
python analyze_skin.py path\to\photo.jpg --model other-model
```

The report prints and is saved in `results/reports/`.

## Benchmark: is it actually accurate?

1. Put test photos in `dataset/original_images/dermatologist_marked/`.
2. Fill in `dataset/labels.csv`, one row per photo, with `present` or `not_visible`
   for each category (leave blank if unsure, and it won't be scored):

   ```
   filename,acne,wrinkles,dark_spots,pigmentation,texture
   photo1.jpg,present,not_visible,present,not_visible,present
   ```

3. Run:

   ```powershell
   python benchmark.py --runs 3
   python benchmark.py --models model-a,model-b --runs 3 --price-in 2.50 --price-out 10
   ```

Output goes to `results/benchmark_<date_time>/`:

| File | What it is |
|---|---|
| `<model>_per_image.csv` | Your label vs the model's answer for each photo (open in Excel) |
| `<model>_raw.jsonl` | The model's full answers |
| `summary.json` | All scores |

### Reading the scores

| Metric | Meaning |
|---|---|
| accuracy | How often the model matched your label |
| precision | When it said "present", how often it was right (low = makes up problems) |
| recall | Of real problems, how many it found (low = misses things) |
| uncertain | How often it answered "uncertain" instead of yes or no |
| consistent | Gave the same answer on every repeat run (needs `--runs 2` or more) |

Each API call costs credit: photos × runs × models = number of calls.
