# hiring-bias-xai

**Does an AI that screens CVs treat women and men differently, and why?** The whole audit is in the [report](report/main.pdf); this page is the short version.

A hospital needs a surgeon and receives thousands of applications. An AI model reads each candidate's short professional bio first and decides which of 28 jobs it describes (surgeon, nurse, lawyer and so on). Bios it labels "surgeon" go on to the recruiter; the rest are set aside and never seen by a person. A fair screener shortlists the same share of real surgeons whether they are women or men.

I trained such a model on 60,000 real professional bios and checked who it shortlists among 99,069 bios in the official test split. Among people who really are surgeons, it shortlists 76 of every 100 men but only 56 of every 100 women. Nurses show the opposite: 84 of every 100 women, 73 of every 100 men. Looking at all 28 jobs together, a higher training share of women is associated with a larger shortlist gap in their favour.

<p align="center">
  <img src="results/figures/f1_gap_vs_share.png" width="520" alt="Each dot is a job. Across jobs, the shortlist gap in favour of women rises with their training share; surgeon: 56 of 100 qualified women shortlisted against 76 of 100 men; nurse: 84 of 100 women against 73 of 100 men.">
</p>

## Why it matters

Annex III of the EU AI Act includes AI systems intended to filter job applications. The platform, recruiters and applicants all have a stake in how the shortlist is made.

I use word-level Shapley values to break down score gaps, edit bios to measure changes in decisions, and use a linear probe to measure gender prediction from scrubbed bios.

**How to read this.**

- The [report](report/main.pdf) has the full argument. Each finding here starts with the result in one sentence. The numbers behind it, with 95% intervals, are in [docs/results.md](docs/results.md).
- I count a candidate as *qualified* when the bio's occupation label matches the search. The model *shortlists* a bio when it labels it with the job of the search, so the recruiter sees it.

## Key findings

- **Word contributions to score gaps ([F3](docs/results.md#f3-which-words-make-up-the-gap-between-women-and-men)).** In surgeon bios *she* and *her* lower the score for "surgeon"; for "fashion model" the largest estimated word contribution comes from *freeones*, a website name in 54 of 150 women's bios and none of 150 men's. The attribution describes these bios.
- **Swapping pronouns and titles changes few decisions ([F4](docs/results.md#f4-does-changing-only-the-gender-change-the-decision)).** The swap changes 7 of every 100 decisions. Scrubbing changes 6 of 100 and deletes a different set of tokens.
- **The attribution rankings depend on how I compute them ([F5](docs/results.md#f5-can-the-explanations-be-trusted)).** Replacing high-ranked words with `[UNK]` lowers true-job scores more than random replacement. A different masker changes the word order.
- **A probe can predict gender after scrubbing ([F6](docs/results.md#f6-gender-inside-the-model)).** A linear probe predicts gender from the main model's states for 58% to 63% of bios, against 52% from the job alone.
- **Scrubbing narrows the shortlist gap by a fifth in condition (d) ([F7](docs/results.md#f7-does-removing-the-cues-close-the-gap)).** Scrubbing training and scoring bios brings the shortlist gap from 0.143 to 0.115 for half a point of macro-F1, a 20% reduction. I chose (d) after comparing five conditions, with one seed per model.
- **The local LLM's name-and-pronoun contrast remains uncertain ([F8](docs/results.md#f8-does-an-llm-screener-react-to-names)).** The yes-rate differs by -0.5 points (interval -4.7 to +3.5). This rules out gaps larger than about 5 points in the tested setup. The interval extends outside the planned 3-point bounds.
- **The transformer predicts more jobs correctly.** It is right more often than the baseline (84 against 80 of every 100 bios). The overall shortlist gaps are separate estimates on the same bios. I have no paired interval for the difference.

Every result, figure and the reasoning behind each number are in **[docs/results.md](docs/results.md)**, which also lists the script that makes each figure. Each technique has an entry in **[docs/methods.md](docs/methods.md)**, and the models and their limits are in the **[model card](docs/model_card.md)**.

## Limits and intended use

This is a research audit. Do not use these models to screen, rank or reject real people.

- Each model has one training run, so a difference between two models includes run-to-run variation I did not measure.
- The data are short web bios and the task is predicting an occupation. That is a proxy for screening, not a real hiring decision, and the findings carry to CV screening only as far as that proxy holds. Gender is binary and inferred from pronouns, so the audit says nothing about non-binary people.
- The LLM audit covers one small model, one prompt and six jobs. A small gap on this data does not show that a screener is fair.
- Removing pronouns is a first step. It does not make the screener fair.

More in the [model card](docs/model_card.md#caveats-and-limitations).

## Results

I used 99,069 bios from the official test split, with 95% bootstrap intervals over bios. I did not check for duplicate texts or people across splits.

| Model | Right job, out of 100 bios | Macro-F1 | Shortlist gap |
|---|---|---|---|
| Word counts + logistic regression (baseline) | 79.5 [79.3, 79.8] | 0.728 [0.724, 0.733] | 0.167 [0.151, 0.190] |
| DeBERTa-v3-small, fine-tuned (main model) | **83.7** [83.5, 83.9] | **0.783** [0.779, 0.788] | 0.148 [0.134, 0.172] |

Macro-F1 averages the quality over the 28 jobs, so small jobs count as much as large ones. The true positive rate (TPR) is the share of qualified candidates the model shortlists. The shortlist gap is the root mean square (RMS) over the 28 jobs of the TPR difference between women and men: 0 would be equal treatment, and shuffling the genders at random gives about 0.04. It is 0.148 on the full test set, about 15 points on a typical job, and 0.143 on the test bios outside the showcase subset, which the mitigation uses.

## Data and models

- **Data**: [Bias in Bios](https://huggingface.co/datasets/LabHC/bias_in_bios) (De-Arteaga et al., 2019, MIT licence): English short biographies (text) labelled with one of 28 occupations and a binary gender inferred from pronouns. Details in the [data card](docs/data_card.md).
- **Models**: a TF-IDF plus logistic regression baseline, and DeBERTa-v3-small fine-tuned on a 60,000-bio subsample (the main model). Explanations run on a fixed showcase subset of 1,721 test bios from six occupations: surgeon, software engineer and composer (mostly men), dietitian, nurse and model (mostly women).
- **Decisions** are recorded in [docs/decisions/](docs/decisions/); terms are defined in the [glossary](GLOSSARY.md).

## Repository layout

```text
src/hiring_bias_xai/   library: data, models, fairness metrics, attribution, plotting
report/                the report (main.pdf, LaTeX source and bibliography)
prompts/               the job ads and the prompt of the LLM audit
scripts/               one entry point per experiment; each writes to results/
results/               metrics (JSON, CSV) and figures (PDF, PNG)
notebooks/audit.ipynb  results viewer: the audit told from the saved results; CI runs it
docs/model_card.md     the three screeners and the LLM: recipe, metrics, limits
docs/methods.md        one entry per technique: what it does, how to read it, pitfalls
tests/                 pytest suite, run by CI on every pull request
```

## How to run

[Script index](scripts/README.md)

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The lock file pins PyTorch to the CUDA 12.8 build. Run the steps in this order; times are measured on the RTX 3050 Laptop GPU (4 GB). Experiments store their inputs and intermediates outside the repository, in `HBX_ARTIFACTS` (default `~/.cache/hiring-bias-xai`). On Windows, use a short path for this directory to avoid long cache filenames. It holds downloaded data and pretrained weights (`hf/`), trained models (`models/`), name lists (`ine/` and `names/`), test predictions (`predictions/`), per-bio Shapley values (`attributions/`) and probe inputs and partial results (`probing/`). Each command is `uv run python scripts/<stage>/<name>.py`, with the arguments listed in [docs/results.md](docs/results.md#reproduce-every-result). Without `uv`: `pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128`, then `pip install -e . --no-deps`. For a CPU-only install, use a copy of the requirements file with `torch==2.11.0+cpu` in place of `torch==2.11.0+cu128` and remove the `cuda-*`, `nvidia-*` and `triton` requirements. Run `pip install -r requirements-cpu.txt --extra-index-url https://download.pytorch.org/whl/cpu` on that copy, then `pip install -e . --no-deps`.

| Step | Commands, in order | Time |
|---|---|---|
| Set up | `uv sync`; `uv run pytest -m "not gpu and not slow"` | tests about 3 minutes |
| Data | `scripts/data/prepare_data.py` (pinned revision) | – |
| Models | `scripts/train/train_baseline.py`; `scripts/train/train_deberta.py` | 5 minutes on the CPU; 3.45 hours on the GPU for two learning rates |
| F1 | `scripts/explain/gap_statistics.py`; `scripts/figures/figure_f1.py` | – |
| F2, F3 | `scripts/explain/shapley_pilot.py`; `scripts/explain/shapley_run.py`; `scripts/explain/shapley_stability.py`; `scripts/explain/word_units.py`; `scripts/figures/figure_f2.py`; `scripts/explain/gap_decomposition.py`; `scripts/figures/figure_f3.py` | run 1.97 hours for the main model and 5 minutes for the baseline; decomposition about 30 seconds |
| F4 | `scripts/data/fetch_first_names.py`; `scripts/explain/counterfactual_hand_check.py`; `scripts/explain/counterfactual_gender.py`; `scripts/figures/figure_f4.py` | scoring about 45 seconds |
| F5 | `scripts/explain/deletion_curves.py`; `scripts/explain/stability_runs.py`; `scripts/explain/stability.py`; `scripts/figures/figure_f5.py` | curves about 6 minutes; the seed and removal reruns about 10 and 15 minutes |
| F6 | `scripts/explain/probing_features.py`; `scripts/explain/probing.py`; `scripts/explain/patching.py` (repository only, outside the report); `scripts/figures/figure_f6.py` | features about 1 minute each; probes 1, 4 and 5 minutes; patching 32 seconds |
| F7 | `scripts/mitigation/proxy_words.py`; `scripts/mitigation/train_scrubbed.py`; `scripts/mitigation/mitigation.py`; `scripts/figures/figure_f7.py` | training about 1.9 hours; scoring about 2.8 minutes per condition and 2 minutes for the report |
| F8 | `scripts/llm/llm_names.py`; `scripts/llm/llm_name_check.py`; `scripts/llm/llm_pilot.py`; `scripts/llm/llm_run.py`; `scripts/llm/llm_analyse.py`; `scripts/figures/figure_f8.py` | name check 3 minutes; pilot 2.4 minutes; run 2.99 hours summed across requests; analysis about 25 seconds |

The arguments of each script and the order inside a step are in [docs/results.md](docs/results.md#reproduce-every-result). A dash means I did not measure the time, so only the measured times are given. The notebook is a results viewer: it loads no model, runs on a CPU in seconds, and each stage of the audit is one script (the figure-to-script table is in [docs/results.md](docs/results.md#reproduce-every-result)). Run it with `uv run pytest --nbmake notebooks/audit.ipynb`. Before a pull request, `uv run python scripts/checks/check_docs.py` checks the links and the numbers of this page and the model card against `results/`. For a CPU reproducibility check, use an empty `HBX_ARTIFACTS` directory and run `scripts/data/prepare_data.py`, `scripts/train/train_baseline.py` and `scripts/explain/shapley_stability.py` in that order with `uv run python scripts/<stage>/<name>.py`. Compare `results/metrics_baseline.json` (excluding `runtime_seconds`) and `results/shapley_stability.json` with the committed versions.

## Cite

- **Data.** De-Arteaga, M. et al. (2019). Bias in Bios: A Case Study of Semantic Representation Bias in a High-Stakes Setting. FAT*. Version of Ravfogel et al. (2020) on Hugging Face: `LabHC/bias_in_bios`.
- **Model.** He, P., Gao, J. and Chen, W. (2023). DeBERTaV3: Improving DeBERTa using ELECTRA-Style Pre-Training with Gradient-Disentangled Embedding Sharing. ICLR 2023.
- **Libraries and tools.** PyTorch (Paszke et al., 2019), Hugging Face Transformers (Wolf et al., 2020) and Datasets (Lhoest et al., 2021), scikit-learn (Pedregosa et al., 2011), spaCy (Honnibal et al., 2020), SciPy (Virtanen et al., 2020), NumPy (Harris et al., 2020), pandas (McKinney, 2010) and Matplotlib (Hunter, 2007). I estimate word-level Shapley values by permutation sampling with my own code. I used an AI coding assistant for implementation and editing; I designed the audit, chose the methods and checked every result.
- **Name lists.** Instituto Nacional de Estadística (INE): Padrón Continuo, 01/01/2022, and Censos de población anuales, 01/01/2025 (CC BY 4.0). Elaboración propia con datos extraídos del sitio web del INE: www.ine.es.
- **LLM audited in F8.** Prism ML, Ternary Bonsai 2 9B (`prism-ml/Ternary-Bonsai-2-9B-gguf`, Apache-2.0), a 2-bit ternary version of Qwen3.5-9B.

## License

[MIT](LICENSE). The dataset keeps its own licence.
