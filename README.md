# GroundTruth Labs

**Verified visual tasks, by construction.** Innodata AI Hackathon 2026, Track 2 (Visual Task Factory).

GroundTruth Labs is a reusable factory that generates visual question-answering tasks whose answers are
correct *by construction*, certifies every task with checks that never involve the models being evaluated,
and then measures where vision models succeed and fail, including whether they are *looking at the image
at all*.

```
data spec --render--> image            (seeded, deterministic, no image model)
   |                    |
   | question program   +--> pixel decoder (image pixels only) --> same program --> answer'  == answer ?
   v
reference answer        +--> twin image (data edited, answer must change)    decoder follows it ?
                        +--> redacted image (evidence blacked out)           decoder must fail ?
```

## Quick start

```powershell
pip install -r requirements.txt
python -m groundtruth run --out runs/release --n 96 --seed 7      # ~2.5 min, no API key needed
python -m pytest -q                                                 # 60 tests
python -m groundtruth verify --run runs/release                     # hash check against manifest.json
```

Open `runs/release/report/gallery.html` for every certified task card and `runs/release/report/findings.md`
for the results.

Add real vision-language models (every reply is cached, so re-runs are free and reproducible):

```powershell
$env:ANTHROPIC_API_KEY = "..."      # and/or GEMINI_API_KEY (only these two providers are supported)
$env:GT_MIN_INTERVAL = "5"          # seconds between calls; useful on a free Gemini tier
python -m groundtruth evaluate --run runs/release --models anthropic:<model>,gemini:<model> --limit 48
python -m groundtruth report --run runs/release
```

`--limit` caps how many tasks are sent (3 calls per task). Use the exact model IDs from your Anthropic and Google
AI Studio accounts.

## What one task package contains

```
tasks/gt-0001/
  image.png        the evaluation image (this is all a model sees)
  twin.png         same question, data minimally edited so the correct answer changes
  ablated.png      the evidence elements redacted; the answer is no longer in the image
  card.png         image + question + answer + derivation + evidence highlighted + proof of validation
  task.json        question, answer, tolerance, options, data spec, evidence ids, twin
  validation.json  every check, its result and the numbers behind it
```

`tasks.jsonl` is a flat export of the same tasks. `manifest.json` holds a SHA-256 for every file, the seed, and
the generation statistics.

## Image families (pluggable renderers)

| family | kinds | what varies |
|---|---|---|
| chart | bar, grouped bar, stacked bar, line, pie | theme, category count, series count, labelled values or read-from-axis, grid, fonts, palette order |
| flow | layered process diagrams | layers, branching, node types, labels |

Adding a family means writing one renderer, one decoder and a few question programs; the rest of the pipeline
(certification, twins, ablation, evaluation, cards, report) is unchanged.

## Question programs (20)

perception (lookup, successor) | comparison (compare, extremum, most_out) | multi-step (rank_k, cross_max_gap, reachable,
path_count) | arithmetic (difference, share) | aggregation (subset_sum, total, stack_total) | counting
(threshold_count, cross_count, count_type, out_degree) | trend (trend_rise, monotonic).
Each program computes its answer from the spec, names its evidence elements, and enforces a visual-margin rule
(values that are too close to call are rejected as ambiguous, not shipped).

## The certification (why the labels can be trusted)

| check | what it proves |
|---|---|
| spec_solver | the answer is computed from data by a program, not by a model |
| pixel_decode | an image-only decoder rebuilds the data from pixels and gets the same answer |
| twin_decode | change the data and the answer changes; the decoder follows the image |
| ablation | black out the evidence and the decoder can no longer answer: the answer is *in* the image |
| text_leak | the answer cannot be read off the question |
| readability | no overlapping labels, evidence large enough to see |
| unique | no duplicate tasks |

**Fault-injection self-test** (`python -m groundtruth selftest`): deliberately broken tasks (wrong reference
answers, stale images, redacted images, thin margins) must all be caught.

## Grounded accuracy

Plain accuracy rewards lucky guesses. A model is **grounded** on a task only if it answers both the original
and the twin correctly; the redacted image measures how often it answers "correctly" with the evidence gone.
Offline controls are included so the metric is calibrated: `harness` (cheater), `random`, `prior` (text-only),
`decoder` (classical pixel decoder, not a learned model).

## Layout

```
groundtruth/   common, render, templates, sampler, decode, validate, selftest, models, scoring, evaluate, cards, report, pipeline, cli
tests/         60 tests (decoder agreement for every kind x template, twins, ablation, scoring, adapters, end-to-end)
docs/          TECHNICAL.md  VALIDATION.md  SUBMISSION.md
runs/release/  the shipped sample run (96 certified tasks)
```

## Declared tools and models

No generative model draws the images, writes the questions or computes the answers. Matplotlib, NumPy and Pillow
only. Optional evaluation targets (Anthropic and Gemini) are called through the standard library.
The code was written with Claude (Anthropic) as the coding assistant.

Created using Anthropic Claude. Keep this on internal versions until a human has reviewed and verified the content.
