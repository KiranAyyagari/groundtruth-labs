# Technical explanation

## Problem and chosen image family
Vision-language models are routinely benchmarked on images whose answers were labelled by people or by other
models. That gives noisy ground truth, answers that leak through the wording, and no way to tell a model that
reads the chart from one that guesses. We chose **business and operations visuals** (bar, grouped bar, stacked
bar, line and pie charts, and layered process diagrams) because a wrong number or a wrong route in an automated
report-reading or workflow-audit setting has a real cost, and because every element has a known data value.

## Design decisions
1. **Truth first, image second.** A seeded data spec is the single source of truth. The image is rendered from it
   (Matplotlib, no image model). The reference answer is computed from the spec by a *question program*, never by
   a model and never from the image.
2. **Questions are programs, not strings.** Each program picks parameters, writes the text (two paraphrases),
   computes the answer and a derivation, lists its **evidence elements**, and declares how to build a twin. This
   makes variation measurable (reasoning type, difficulty, structure) instead of cosmetic.
3. **Margins instead of hope.** A program raises `Ambiguous` when the visual difference that decides the answer is
   smaller than 4.5 percent of the axis range, so unreadable questions are rejected at generation time.
4. **Certification is independent of the evaluated models.** See VALIDATION.md.
5. **Counterfactual twin per task.** The data is minimally edited (1-2 elements, or 1-2 edges/types) until the
   correct answer changes, then re-validated. A model that ignores the image cannot answer both.
6. **Evidence ablation per task.** The elements the answer depends on are redacted. A correct reply on the
   redacted image is a guess, and is counted as leakage.
7. **Grounded accuracy** (original and twin both correct) is the headline metric; plain accuracy is reported
   with Wilson 95 percent intervals.
8. **Offline controls** (harness, random, prior, decoder) calibrate the metrics, so the report is meaningful even
   before an API key is available.

## Variation strategy
Variation is planned over a grid, not sampled blindly: every (family, kind, template) combination is enumerated
(53 of them), shuffled by seed, and cycled; labelled-values versus read-from-axis alternates per cycle; boolean
templates alternate yes/no so the answer is balanced. Within a combination the data, theme (5 chart themes, 3
process themes), category count (4-7), series count (1-3), grid, font, palette order and paraphrase all vary.
Reasoning types: perception, comparison, counting, aggregation, arithmetic, trend, multi-step. Difficulty (1-5)
is computed from reasoning depth, whether values are labelled, and clutter. Visual relationships differ across
kinds: magnitude (bars), proportion (pie), composition (stacked), change over time (line), connectivity (flow).

## Reproducibility
`python -m groundtruth run --seed 7` regenerates the same specs, questions and answers. `manifest.json` stores a
SHA-256 for every shipped file; `python -m groundtruth verify` recomputes them. Model replies are cached by
(image bytes, prompt, model) so evaluation re-runs are free.

## Reused components and tools (declared)
Python, Matplotlib, NumPy, Pillow, pytest. No pre-trained model draws images or writes questions. Evaluation
adapters (Anthropic and Gemini) use only the Python standard library. The code was developed with
Claude (Anthropic) as the coding assistant.

## Model choices
The shipped report contains offline controls only. Real models are plugged in with `--models`. The adapters were
exercised by unit tests that check request payloads; they have **not** been run against live APIs in this
release (no key was available in the build environment).

## Limitations
- Synthetic, clean images; real-world scans, photos and dense dashboards are out of scope for this release.
- The decoder shares hints with the generator (category order, legend colours, axis maximum) and the question
  program; it does not see values or edges. Node label text is not decoded from pixels.
- Direction of flow arrows is verified with an arrowhead-mass heuristic; the layout only allows left-to-right edges.
- Ablation on line charts leaves neighbouring points, so interpolation can leak; this is measured, not assumed away.
- Two-option and yes/no questions have a 50 percent chance level; use grounded accuracy for them.
- No human audit is included; `docs/SUBMISSION.md` lists how to add one.
