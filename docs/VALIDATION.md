# Validation

"Independent of the evaluated model" is defined here precisely, because it is the criterion most easily claimed
and least often shown.

## Information flow
```
spec (data) --question program--> reference answer                    (origin of the label)
spec --render--> image
image pixels + viewer-readable hints --decoder--> data' --same program--> answer'
```
* **Reference answer:** needs the spec. No model, no image.
* **Decoder answer:** needs the image and what any viewer reads from legends and axes (chart kind, category
  order, legend colours, axis maximum, node slots and labels). It never receives the values or the edge list.
  Axes geometry (frame, baseline, top) is found by spine detection in the pixels, not copied from the renderer.
* The two paths share the question program, so the check proves the **image encodes the data the answer was
  computed from**. It does not prove the question is a good question; margins, text-leak and readability checks
  do that.
* No evaluated model is involved anywhere in certification. Evaluated models only ever receive `image.png`,
  `twin.png` and `ablated.png`.

## Checks per task (all hard unless noted)
1. `spec_solver`: recompute the answer under strict margin rules.
2. `readability`: tick labels and value labels do not overlap; evidence elements exist and are at least 60 px.
3. `pixel_decode`: decoded answer equals the reference within the task tolerance; the decoded-versus-true data
   error is recorded (max error is typically around one pixel of axis height).
4. `twin_decode`: the twin has a different answer and the decoder returns the twin answer from the twin image.
5. `ablation`: with the evidence redacted the decoder must not return the reference. For yes/no and two-option
   questions this is *soft* (a 50 percent coincidence is allowed and recorded).
6. `text_leak`: numeric answers do not appear in the question; category answers do not appear except in
   two-option compare questions.
7. `unique`: no repeated (template, parameters, data) signature.

Rejected candidates are logged with the failing checks in `rejects.jsonl` (the shipped run rejected 1 of 97).

## Fault-injection self-test
`python -m groundtruth selftest --out runs/release`

| fault | how it is injected | what must catch it |
|---|---|---|
| wrong_answer | reference replaced by a different answer outside tolerance | pixel_decode |
| stale_image | answer of the original shipped with the twin image | pixel_decode |
| redacted_image | evidence blacked out, answer kept (yes/no and two-option excluded) | pixel_decode |
| thin_margin | the two compared values made 1 unit apart (compare, extremum, threshold_count) | spec_solver margin |

All four must be caught 100 percent of the time (see `runs/release/selftest.json`). Note what this does and does
not show: it shows the certification is not a rubber stamp for these fault classes. It does not show the
decoder catches faults it shares with the generator (for example a systematic mislabelling of categories); a
human audit would.

## Controls that calibrate the metrics
| control | expected | meaning |
|---|---|---|
| harness | 100 / 100 / 100 percent (orig, twin, redacted) | a model that ignores the image is exposed by the redaction column |
| random | chance | floor |
| prior | low original, **0 percent grounded** | the wording alone carries no answer |
| decoder | about 100 / 100 / about 0 percent | the image alone suffices; the evidence carries the answer |

## Adding a human audit (recommended before Dec 20)
Open 30 random `card.png` files, answer the question from `image.png` only, and record agreement with the
reference. Report the agreement and Wilson interval next to the automated checks.
