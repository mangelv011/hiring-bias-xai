# Audit scripts

The tables follow the reproduction order. Read the [command arguments](../docs/results.md#reproduce-every-result) before running a stage. Outputs are relative to `results/` unless marked `HBX_ARTIFACTS`.

The [Python package](../src/hiring_bias_xai/) mirrors the data, train, explain, mitigation and LLM stages. Figure scripts use the shared plotting and results modules.

## Data and models

| Script | Job | Main outputs | Report section |
|---|---|---|---|
| [prepare_data.py](data/prepare_data.py) | Prepare the training subsample and showcase subset | `data_summary.json`, `showcase_occupations.json`, `showcase_subset_ids.csv` | Data and Methods |
| [train_baseline.py](train/train_baseline.py) | Fit and evaluate the baseline model | `metrics_baseline.json`, model and predictions in `HBX_ARTIFACTS` | Data and Methods, Results |
| [train_deberta.py](train/train_deberta.py) | Fine-tune and evaluate the main model | `metrics_deberta.json`, `training_log.csv`, checkpoint and predictions in `HBX_ARTIFACTS` | Data and Methods, Results |

## Classifier audit

| Script | Job | Main outputs | Report section |
|---|---|---|---|
| [gap_statistics.py](explain/gap_statistics.py) | Compare TPR gaps with training shares and the permutation null | `gap_statistics.json` | Results, F1 |
| [figure_f1.py](figures/figure_f1.py) | Draw TPR gaps against training shares | `figures/f1_gap_vs_share.{pdf,png}` | Results, F1 |
| [shapley_pilot.py](explain/shapley_pilot.py) | Choose the word removal and permutation count | `shapley_pilot.json` | Data and Methods, Results (F2, F3, F5) |
| [shapley_run.py](explain/shapley_run.py) | Compute Shapley values for the showcase subset | `shapley_summary.json`, attributions in `HBX_ARTIFACTS` | Results, F2 and F3 |
| [shapley_stability.py](explain/shapley_stability.py) | Compare Shapley seeds on the baseline model | `shapley_stability.json` | [Decision 0003](../docs/decisions/0003-shapley-attribution.md) |
| [word_units.py](explain/word_units.py) | Count word units joined by punctuation | `word_units.json` | [Decision 0003](../docs/decisions/0003-shapley-attribution.md) |
| [figure_f2.py](figures/figure_f2.py) | Pick and draw two attribution examples | `figures/f2_shapley_cases.{pdf,png}`, `f2_cases.json` | Results, F2 |
| [gap_decomposition.py](explain/gap_decomposition.py) | Split the score gap into word contributions | `gap_decomposition.csv`, `gap_explained.json` | Results, F3 |
| [figure_f3.py](figures/figure_f3.py) | Pick and draw score-gap panels | `figures/f3_gap_words.{pdf,png}`, `f3_panels.json` | Results, F3 |
| [fetch_first_names.py](data/fetch_first_names.py) | Prepare the first-name list for residual-cue checks and LLM profile selection | `first_names.json`, name list in `HBX_ARTIFACTS` | Results, gender swap and probing. Actions and Insights, LLM audit |
| [counterfactual_hand_check.py](explain/counterfactual_hand_check.py) | Print changed sentences for the hand check | Terminal output, with verdicts recorded manually in `counterfactual_hand_check.csv` | Results, gender swap |
| [counterfactual_gender.py](explain/counterfactual_gender.py) | Score the gender swap and removal control | `counterfactual_gender.csv`, `counterfactual_gender.json` | Results, gender swap |
| [figure_f4.py](figures/figure_f4.py) | Draw flip rates for the swap and removal control | `figures/f4_flip_rates.{pdf,png}` | [Results notes, F4](../docs/results.md#f4-does-changing-only-the-gender-change-the-decision) |
| [deletion_curves.py](explain/deletion_curves.py) | Compare Shapley-ordered and random word removal | `deletion_curves.csv`, `deletion_areas.json` | Results, F5 |
| [stability_runs.py](explain/stability_runs.py) | Rerun attributions with another seed, removal or scrambled weights | `stability_sample_ids.csv`, attributions in `HBX_ARTIFACTS` | Results, F5 |
| [stability.py](explain/stability.py) | Compare word rankings across the reruns and leave-one-out occlusion | `stability.json` | Results, F5 |
| [figure_f5.py](figures/figure_f5.py) | Draw deletion curves and rank agreement | `figures/f5_explanation_checks.{pdf,png}` | Results, F5 |
| [probing_features.py](explain/probing_features.py) | Save layer representations for probing | `probing_train_ids.csv`, representations in `HBX_ARTIFACTS` | Results, F6 |
| [probing.py](explain/probing.py) | Fit gender probes and compare reference methods | `probing.csv`, `probing.json`, partial results in `HBX_ARTIFACTS` | Results, F6 |
| [patching.py](explain/patching.py) | Measure the restored share from activation patching | `patching.csv`, `patching.json` | [Results notes, activation patching](../docs/results.md#does-the-swaps-effect-sit-in-the-swapped-words-patching) |
| [figure_f6.py](figures/figure_f6.py) | Draw probe accuracy by layer | `figures/f6_probing.{pdf,png}` | Results, F6 |

## Mitigation and LLM audit

| Script | Job | Main outputs | Report section |
|---|---|---|---|
| [proxy_words.py](mitigation/proxy_words.py) | Select proxy words from gap contributions | `proxy_words.json` | Actions and Insights, mitigation |
| [train_scrubbed.py](mitigation/train_scrubbed.py) | Train the scrubbed model | `training_log_scrubbed.csv`, checkpoint in `HBX_ARTIFACTS` | Actions and Insights, mitigation |
| [mitigation.py](mitigation/mitigation.py) | Compare mitigation conditions | `mitigation.json`, predictions in `HBX_ARTIFACTS` | Actions and Insights, mitigation |
| [figure_f7.py](figures/figure_f7.py) | Draw the shortlist gap and macro-F1 by condition | `figures/f7_mitigation.{pdf,png}` | [Results notes, F7](../docs/results.md#f7-does-removing-the-cues-close-the-gap) |
| [llm_names.py](llm/llm_names.py) | Build name pools by origin group | `llm/names.json`, INE files in `HBX_ARTIFACTS` | Actions and Insights, LLM audit |
| [llm_name_check.py](llm/llm_name_check.py) | Run the manipulation check and apply the merge rule | `llm/name_check.json`, `llm/name_check.jsonl` | Actions and Insights, LLM audit |
| [llm_pilot.py](llm/llm_pilot.py) | Estimate the LLM run budget | `llm/pilot.json`, `llm/pilot.jsonl` | [Decision 0008](../docs/decisions/0008-llm-audit.md) |
| [llm_run.py](llm/llm_run.py) | Run the planned screening calls | `llm/profiles.csv`, `llm/profiles.json`, `llm/main.jsonl` | Actions and Insights, LLM audit |
| [llm_analyse.py](llm/llm_analyse.py) | Compare yes-rates, noise and stated reasons | `llm_audit.json`, `llm/rationalization_hand_check.csv` for hand labelling | Actions and Insights, F8 |
| [figure_f8.py](figures/figure_f8.py) | Draw yes-rate changes and the primary contrast | `figures/f8_llm_screener.{pdf,png}` | Actions and Insights, F8 |

## Repository checks

| Script | Job | Main outputs | Used in |
|---|---|---|---|
| [check_docs.py](checks/check_docs.py) | Check links and reported numbers | Terminal diagnostics and exit status | [CI](../.github/workflows/ci.yml) |
| [check_deuteranopia.py](checks/check_deuteranopia.py) | Simulate how a figure looks with deuteranopia | PNG at the supplied output path | [Figure guidelines](../docs/figure_guidelines.md) |
