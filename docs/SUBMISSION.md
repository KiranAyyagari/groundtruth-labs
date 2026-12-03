# Submission kit

## Prototype brief (paste into the portal)
GroundTruth Labs is a reusable Track 2 factory that generates visual question-answering tasks whose answers are
correct by construction. Charts and process diagrams are rendered from a seeded data spec; each question is a
program that computes its own answer and names its evidence. Every task is certified without any evaluated
model: an image-only pixel decoder must rebuild the data and reproduce the answer, a counterfactual twin (data
edited so the answer changes) must be followed by the decoder, and a redacted-evidence image must defeat it. A
fault-injection self-test shows the certification catches deliberately broken tasks. Models are scored on
original, twin and redacted images, giving a grounded-accuracy metric that separates real reading from lucky
guessing. 96 certified tasks, 20 question programs, 6 chart/diagram kinds ship with the repo; one command
regenerates them.

**Technology:** Python, Matplotlib, NumPy, Pillow, pytest; evaluation adapters for Anthropic and Gemini
(standard library). Built with Claude (Anthropic) as coding assistant.

## Where this sits against other public Track 2 repos (read from their READMEs, 2 Dec)
| repo | strength | what GroundTruth Labs does differently |
|---|---|---|
| NEEDLEPOINT (instruments, wiring) | most complete validation docs, human blind audit, Harbor export, live studio, real frontier-model results | Different family (business charts/flows). We match the independent-decoder and grader-fault ideas; we do **not** have a human audit or real model results yet. |
| Profit & Lens (financial documents) | scale (4,817 tasks), OCR read-back, real model results | We use a pixel decoder not OCR, and add counterfactual twins and redaction. We are much smaller. |
| MISREAD (decision charts) | clean/trap minimal pairs, 8 gates, demo video, open-weight model results | Same family overlap. Their pair tests chart *traps*; our twin tests whether the **answer follows the data**. |
| NavProbe (floor maps) | decoder from pixels, human audit, reproducibility checks | Different family; narrower headroom in their results. |
| visual-task-factory (harshtripathi272) | dual path with pixel re-derivation on bars, pies, tables, clocks | Closest in method. We add twins, redaction, grounded accuracy, self-test, a second family, task cards. |
| VisForge, Called Shot, Team 6 | breadth of families; pre-registered wrong answers | We emphasise certification evidence over family count. |

Honest position: strong, original method and evidence; **smaller scale, fewer image families, no real-model
results or human audit yet, no video yet**. Those are the gaps to close before Dec 6 / Dec 20.

## Deck outline (use the official template from the portal; do not substitute another)
1. **Problem and why it matters** - mislabelled benchmarks; a wrong number from an AI report reader costs money. (impact 15%)
2. **Factory in one picture** - data spec -> image -> decoder -> twin -> redaction. (implementation 25%)
3. **Anatomy of a task package** - show one `card.png` full-screen. (communication)
4. **Certification** - the seven checks; show the fault-injection table (100 percent caught). (validity 25%)
5. **Variation** - the 53-cell grid, 20 programs, 7 reasoning types, difficulty spread chart. (variation 20%)
6. **Grounded accuracy** - control table: harness / random / prior / decoder, then real models. (originality 15%)
7. **Findings** - strengths and weaknesses by reasoning type and chart type (from `findings.md`).
8. **Limitations** - honest list from TECHNICAL.md.
9. **Reusability and roadmap** - add a family = renderer + decoder + programs; next: real scans, human audit.

## Video script (about 3 minutes, one take)
- 0:00 Problem in two sentences.
- 0:20 Terminal: `python -m groundtruth run --n 24` scrolling (use `--n 24` for speed or show the pre-generated log).
- 1:00 Open `report/gallery.html`; click one chart card and one flow card. Read the question, the answer, point at the
  red evidence boxes, then at the validation ticks.
- 1:40 Show twin and redacted thumbnails: "change the data and the answer changes; hide the evidence and the decoder fails."
- 2:10 Show `findings.md` table and `selftest.json` (all faults caught).
- 2:40 Real-model results and what they reveal (after you run them), limitations, close.

## Checklist before submitting (portal closes Dec 6)
- [ ] Create or confirm your team in Team Management (solo is allowed).
- [ ] Push this folder to a **public** GitHub repo (do not commit `runs/release/results/cache` if it holds API replies you do not want public).
- [ ] Run at least two real vision models with `--limit 48` and rebuild the report (see README). Paste the findings.
- [ ] Optional but valuable: a 30-task human audit (see VALIDATION.md).
- [ ] Record the video, upload, paste link.
- [ ] Build the deck in the **official template**.
- [ ] Fill brief, technology, repo link, video link, deck.
- [ ] Re-read the problem statement: image + question + answer + validation proof per task; pipeline, outputs, findings on model strengths and weaknesses.
