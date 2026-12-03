# Findings

Run: seed 7, 96 certified tasks (97 attempts, 1 rejected). Each task is evaluated in three conditions (original, counterfactual twin, redacted evidence), so each model answered 3 x N questions.

## 1. Certification evidence

- Families: {'chart': 84, 'flow': 12}; chart kinds / flow: {'stacked_bar': 17, 'grouped_bar': 18, 'line': 23, 'bar': 13, 'pie': 13, 'flow': 12}
- Reasoning types: {'multi-step': 17, 'aggregation': 16, 'perception': 12, 'comparison': 19, 'counting': 17, 'arithmetic': 11, 'trend': 4}
- Difficulty spread: {'1': 4, '2': 28, '3': 36, '4': 22, '5': 6}; values labelled vs read from axis: {'True': 58, 'False': 38}
- Distinct question texts: 95 of 96; distinct structures (kind x template x size x labelling): 95
- Rejected at generation: {'failed:readability': 1}

**Fault-injection self-test** (certification must catch deliberately broken tasks):

| fault | injected | caught | rate |
|---|---|---|---|
| wrong_answer | 96 | 96 | 100.0% |
| stale_image | 96 | 96 | 100.0% |
| redacted_image | 84 | 84 | 100.0% |
| thin_margin | 26 | 26 | 100.0% |

## 2. Results

| model | original | 95% CI | twin | **grounded** (orig and twin) | redacted image answered like original | unparseable |
|---|---|---|---|---|---|---|
| decoder | 100.0% | 96-100 | 100.0% | **100.0%** | 1.0% | 0.0% |
| harness | 100.0% | 96-100 | 100.0% | **100.0%** | 100.0% | 0.0% |
| prior | 17.7% | 11-27 | 22.9% | **0.0%** | 17.7% | 0.0% |
| random | 14.6% | 9-23 | 15.6% | **4.2%** | 18.8% | 0.0% |

![grounding](grounding.png)
![by reasoning](accuracy_by_reasoning.png)
![difficulty](difficulty.png)

### How to read the controls

- **harness** returns the reference answer in every condition. It must score 100% original, 100% twin and 100% on the redacted image: the metric correctly exposes a model that ignores the image.
- **random** is the chance floor for each answer space.
- **prior** sees only the question text (leave-one-out majority per template). Because every twin flips the answer, a text-only guesser cannot be grounded; its score bounds how much of the benchmark is solvable without the image.
- **decoder** is a classical pixel decoder, not a learned model. It recovers the data from pixels and answers; its high original/twin accuracy and collapse on redacted images show the image alone is sufficient and the evidence is what carries the answer.

## 3. Strengths and weaknesses by reasoning type

**decoder**
- strongest: trend 100% (4/4), perception 100% (12/12)
- weakest: arithmetic 100% (11/11), aggregation 100% (16/16)
- by chart type: bar 100%, flow 100%, grouped_bar 100%, line 100%, pie 100%, stacked_bar 100%
- by labelling: labelled 100%, read from axis 100%
- error types: none

**prior**
- strongest: comparison 32% (6/19), counting 29% (5/17)
- weakest: trend 0% (0/4), perception 0% (0/12)
- by chart type: bar 8%, flow 8%, grouped_bar 22%, line 17%, pie 31%, stacked_bar 18%
- by labelling: labelled 21%, read from axis 13%
- error types: wrong_choice 28, magnitude_error 19, misattribution 11, count_error 7, off_by_one 7, flipped_yes_no 4, near_miss 3

**random**
- strongest: trend 75% (3/4), multi-step 29% (5/17)
- weakest: counting 0% (0/17), aggregation 0% (0/16)
- by chart type: bar 8%, flow 17%, grouped_bar 17%, line 22%, pie 8%, stacked_bar 12%
- by labelling: labelled 12%, read from axis 18%
- error types: wrong_choice 27, magnitude_error 16, misattribution 15, off_by_one 12, count_error 7, near_miss 4, flipped_yes_no 1

> No vision-language model has been run on this release yet; the table above contains the offline controls only. Run `python -m groundtruth evaluate --run <dir> --models anthropic:<model>,gemini:<model>` and rebuild this report to add real models.

## 4. Limitations (honest)

- Images are synthetic and clean; real-world charts add scan noise, unusual fonts and dense layouts.
- The pixel decoder shares viewer-readable hints (legend colours, category order, axis maximum) and the question program with the generator; it does not see values or edges. Node label text is not decoded from pixels.
- Evidence ablation on line charts removes a band around each point; neighbouring points still allow interpolation, which is why leakage is reported, not assumed zero.
- Boolean and two-option questions have a 50% chance level; the grounded metric (original and twin) is the honest measure for them.
- Numeric answers use relaxed accuracy (2% of the axis range per read value); counts are exact.
- Per-cell sample sizes are small at this release size; confidence intervals are Wilson 95% intervals.