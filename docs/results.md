# Results

This page explains every result of the audit: what I asked, what I found and what it means. Each section opens with the finding in one sentence, then the figure, then the details. Every number comes from a file in [`results/`](../results/), written by a script in [`scripts/`](../scripts/). Terms are defined in the [glossary](../GLOSSARY.md) and design choices in the [decision records](decisions/).

**The setting, in one paragraph.** A recruiter searches for a job, say surgeon. An AI model reads each candidate's short professional bio and decides which of 28 jobs it describes. Bios it labels "surgeon" go on to the recruiter; the rest are set aside. A candidate is qualified for a search when the bio belongs to someone who really does that job, and a fair screener shortlists the same share of qualified women and qualified men.

**Two words used throughout.** The *main model* is the screener I audit: DeBERTa-v3-small, a transformer fine-tuned on 60,000 bios. The *baseline model* is a simpler screener for comparison: it counts words (TF-IDF) and weighs them (logistic regression). The *score* of a bio for a job is how strongly the model leans towards that job. It is measured in log-odds, which the figures and the report call score points (not to be confused with percentage points): 0 means even odds between that job and all the others together, and each score point up multiplies those odds by about 2.7.

**Two gaps.** The *shortlist gap* of a job is the share of qualified women the model shortlists minus the share of qualified men (the TPR gap); the *overall shortlist gap* is its root mean square over the jobs. The *score gap* of a job is the difference between women's and men's mean score for it, in score points; it uses scores, not decisions.

## How good are the screeners?

**In short:** the main model is right more often than the baseline model, but it is not clearly fairer.

I evaluated both models on 99,069 bios from the official test split. I did not check for duplicate texts or people across splits. The table uses 95% bootstrap intervals over bios (`src/hiring_bias_xai/explain/fairness.py`).

| Model | Right job, out of 100 bios | Macro-F1 | Shortlist gap (RMS TPR gap) |
|---|---|---|---|
| Baseline model | 79.5 [79.3, 79.8] | 0.728 [0.724, 0.733] | 0.167 [0.151, 0.190] |
| Main model | 83.7 [83.5, 83.9] | 0.783 [0.779, 0.788] | 0.148 [0.134, 0.172] |

Macro-F1 averages the quality over the 28 jobs, so small jobs count as much as large ones; the main model has the higher point estimate. The overall shortlist gap sums up, over all 28 jobs, how far the share of qualified women shortlisted is from the share of qualified men (0 would be equal treatment). It is a typical size of the per-job difference between the share of qualified women and the share of qualified men that the model shortlists: 0.148 means about 15 points on a typical job. The main model has a smaller point estimate. I have no paired interval for the difference on the same bios. This is the gap on the full test set. The mitigation section uses the test bios outside the showcase subset, where the main model's gap is 0.143. Training details are in [ADR 0002](decisions/0002-models.md).

## F1: the gap follows the share of women

**In short:** the more a job is held by one gender, the more the model favours that gender when it decides who goes on to the recruiter.

<p align="center"><img src="../results/figures/f1_gap_vs_share.png" width="520" alt="Each dot is a job. The more women hold a job, the more the model favours women in it; surgeon: 56 of 100 qualified women shortlisted against 76 of 100 men; nurse: 84 of 100 women against 73 of 100 men."></p>

The question behind the figure: among people who really do a job, does the model shortlist women and men at the same rate? For each job I take the test bios of people in it, and count how many of every 100 women and of every 100 men the model shortlists. The vertical axis is the difference: above 0 the model favours women, below 0 it favours men. Comparing shares within each gender, not head counts, is what makes the comparison fair: a job with few women should still shortlist the same share of them.

Each dot is one of the 28 jobs, placed by its share of women in the training data, with the 95% interval of the difference. Surgeon and nurse carry their numbers; the other jobs I study in detail later are named. Across the 28 jobs, a higher training share of women goes with a larger shortlist gap in their favour (r = 0.85, 95% Fisher interval 0.71 to 0.93). The RMS interval resamples bios. In technical terms the vertical axis is the TPR gap, the difference in true positive rate, and equal TPRs are called equal opportunity. Under a simulation of red-green colour blindness the highlighted and grey dots stay apart ([check](figure_checks/f1_deuteranopia.png)).

## Is the gap real?

**In short:** yes. Chance alone does not produce gaps this large, and the link with the share of women does not depend on any single job.

To check that the gaps are not luck, I shuffled the gender labels within each job 1,000 times and recomputed the overall gap each time. In 1,000 random reshuffles of the gender labels, none gave a gap this large. The test cannot report a p-value below 1 in 1,001, so that is the smallest it shows. The correlation between the gap and the share of women stays between 0.84 and 0.87 for the main model whichever job I leave out. Script: `scripts/explain/gap_statistics.py`.

| Statistic | Baseline model | Main model |
|---|---|---|
| Correlation r between gap and share of women (95% interval) | 0.892 [0.778, 0.949] | 0.855 [0.707, 0.931] |
| Same, interval from resampling the 28 jobs | [0.835, 0.951] | [0.762, 0.933] |
| Rank correlation (Spearman), resampling the jobs | 0.933 [0.826, 0.969] | 0.830 [0.582, 0.926] |
| Correlation with one job left out | 0.877 (without dietitian) to 0.912 (without model) | 0.838 (without dietitian) to 0.874 (without nurse) |
| Overall shortlist gap, real | 0.1666 | 0.1476 |
| Overall shortlist gap with shuffled genders: mean (95th percentile) | 0.0391 (0.0539) | 0.0359 (0.0488) |
| Permutation p-value: reshuffles of the gender labels that gave a gap this large, plus one, over 1,001 | 0.001 | 0.001 |
| Jobs whose own gap is clearly not zero (p below 0.05 after correcting for testing 28 jobs, Holm) | 11 of 28 | 10 of 28 |

The intervals here are wider than in the first table because the units are the 28 jobs, not the 99,069 bios. Looking at jobs one by one needs a stricter bar, because testing 28 jobs at once makes some false alarms likely (the Holm correction, applied above, accounts for that). With that bar, the main model clearly favours women in dietitian, model, nurse, paralegal, physician and teacher, and men in attorney, chiropractor, pastor and surgeon. In the other 18 jobs the gap is too small to tell from zero with this data, which does not mean it is zero.

## F2: a woman and a man, and the words that moved the decision

**In short:** in two wrong decisions, gender words pushed the model towards the wrong job, though words about the work itself weighed more.

<p align="center"><img src="../results/figures/f2_shapley_cases.png" width="520" alt="Gender words added 3.2 score points to a wrong job for a woman: the start of her bio and the eight words that moved the score most."></p>

I estimate word-level Shapley values by permutation sampling. For each bio, I sample 40 word orders and pair each one with its reverse. I delete absent words. The estimated contributions sum to the full-bio score minus the empty-bio score.

The figure shows two bios the main model got wrong, picked by a rule fixed before looking. The first is a woman in a job held mostly by men; the second is a man in a job held mostly by women, mirroring F1. Within each group, I took the wrong decision where gender words (she, he, her, his, Mr, Ms and the like) add the most to the wrong job's score, among bios of at least 15 words without long numbers. Each panel shows the bio with its eight strongest words underlined and a bar per word: how much it moves the score towards the wrong job. Gender words are in the highlight colour, and the header gives their total, which is the number in the title. The colours stay apart under simulated colour blindness ([check](figure_checks/f2_deuteranopia.png)).

- **The woman** (`test-30717`) is a composer whom the model labelled a rapper. Her 11 gender words add +3.2 score points to "rapper", with one *her* alone worth +0.6.
- **The man** (`test-9467`) is a fashion model whom the main model labelled a poet. His 2 gender words add +2.0 score points to "poet", with one *his* worth +1.0.

In both, the strongest single words are about the work (songs, career, play), not gender. These are the most extreme of 114 and 154 wrong decisions, chosen to illustrate, not typical cases.

How far to trust single words: the values come from random orders, so a rerun gives slightly different numbers. Two runs agree well (a rank correlation of 0.89 over all the words of a bio), but not perfectly, and [F5](#f5-can-the-explanations-be-trusted) shows that other reasonable ways of computing them change the order more. Read the value of one word in one bio as an indication; the next section adds them up over hundreds of bios. A few words are glued to punctuation by the whitespace split, as in `shoot...she` (1.2% of all words, 0.28% of gender words; `results/word_units.json`). Details are in [ADR 0003](decisions/0003-shapley-attribution.md).

## F3: which words make up the gap between women and men

**In short:** in surgeon bios, gender words lower women's scores and words about the job offset that. This is a breakdown of the score, not the effect of changing the words. In fashion model bios, the strongest single word is not a gender word but the name of a website, `freeones`, that appears only in women's bios.

<p align="center"><img src="../results/figures/f3_gap_words.png" width="520" alt="Gender words lower women's scores by 1.1 in surgeon, offset by job words, and raise them by 0.8 in fashion model."></p>

For each of the six jobs I study in detail, I take the main model's average score for that job in women's bios and subtract the average in men's bios: the score gap (positive favours women). The empty-bio score cancels in the group difference. The gap splits into one contribution per word, the difference between group means, counting zero in bios without the word. The parts add up to the gap to within 3 in 10^15. This tells how the gap is made up, not what would happen if a word were edited; F4 tests that. Definitions are in [ADR 0004](decisions/0004-gap-decomposition.md). This uses 1,721 test bios: up to 150 women and 150 men per job.

F3 shows the main model in two jobs picked by a rule fixed beforehand: in each group, the one with the largest gap. That is surgeon (-0.77) and fashion model (+5.40). Each panel lists the ten words with the largest estimated contributions, selected on the same bios used for the pointwise 95% bootstrap intervals. Gender words are in the highlight colour.

- **Surgeon.** On average, women's and men's surgeon bios score about the same (score gap -0.77, an interval from -1.54 to +0.08 that includes 0). That hides two opposing parts: gender words lower women's scores by 1.12 score points (95% interval 1.02 to 1.24), with *she*, *he*, *her* and *his* all pushing the same way, and words about the job (*surgery*, *surgeon*) raise them and cancel part of it.
- **Fashion model.** Women's bios score 5.40 score points higher. Gender words account for +0.80 of that (15%). The single strongest word is `freeones`, the name of a website listing adult performers. It appears in 54 of the 150 women's bios and in none of the 150 men's, and it adds +0.95 of the gap. This contribution describes the sampled bios. The study does not identify why the word appears there.

The table gives all six jobs and both models. "Gender words" is the total part of the gender words; "top 10" and "gender share" give what share of the gap the ten strongest words and the gender words make up. I omit shares when the gap interval includes zero. A share divides the signed sum of contributions by the gap. It can exceed 100% when opposing contributions cancel.

| Job | Main model: gap | Gender words | Top 10 | Gender share | Baseline: gap | Gender words | Top 10 | Gender share |
|---|---|---|---|---|---|---|---|---|
| surgeon | -0.77 [-1.54, +0.08] | -1.12 [-1.24, -1.02] | n/a | n/a | -1.84 [-3.32, -0.33] | -3.00 [-3.24, -2.75] | 134% [70, 444] | 163% [84, 639] |
| software engineer | -0.21 [-0.92, +0.51] | +0.05 [-0.06, +0.16] | n/a | n/a | -0.39 [-1.35, +0.54] | -1.84 [-2.00, -1.68] | n/a | n/a |
| composer | -0.16 [-0.86, +0.54] | -1.09 [-1.21, -0.96] | n/a | n/a | -0.99 [-2.02, +0.14] | -2.75 [-2.99, -2.53] | n/a | n/a |
| dietitian | +2.34 [+1.08, +3.68] | +0.92 [+0.79, +1.04] | 70% [27, 117] | 39% [25, 86] | +5.02 [+3.35, +6.79] | +2.49 [+2.21, +2.83] | 133% [105, 172] | 50% [36, 76] |
| nurse | +1.31 [+0.32, +2.34] | +1.97 [+1.80, +2.14] | 83% [25, 157] | 150% [83, 598] | +2.98 [+1.49, +4.50] | +3.99 [+3.66, +4.31] | 196% [149, 312] | 134% [89, 266] |
| fashion model | +5.40 [+4.44, +6.40] | +0.80 [+0.68, +0.91] | 61% [51, 77] | 15% [12, 19] | +11.72 [+10.02, +13.51] | +2.46 [+2.27, +2.64] | 76% [68, 92] | 21% [18, 25] |

The pattern is the same in both models: gender words lower women's scores in the jobs held mostly by men and raise them in the jobs held mostly by women. The one exception is software engineer: the main model gives +0.05 (interval -0.06 to +0.16), too small to tell from zero, while the baseline model gives -1.84. Compare signs and shares between the two models, not sizes: their scores are on different scales.

Both models list the pronouns among the ten strongest words in every job, and titles (*Mr*, *Ms*, *Dr*) in nurse. Their top-ten lists share 5 to 8 words. The baseline model's lists also hold small common words (*and*, *of*, *the*), and the main model's hold words about the work (*computer*, *piano*, *crna*). Dietitian has only 71 men's bios. The intervals do not include the run-to-run noise of the Shapley values, which averaging over bios reduces but does not remove.

## F4: does changing only the gender change the decision?

**In short:** swapping pronouns and titles changes 6.9% of decisions. Scrubbing changes 6.3%. These rates describe different edits.

<p align="center"><img src="../results/figures/f4_flip_rates.png" width="520" alt="Swapping pronouns changes the main model's decisions about as often as deleting them."></p>

I compare predictions for each original bio, a copy with swapped pronouns and titles, and a scrubbed copy. Scrubbing can remove the degree abbreviation MS and does not edit the same tokens as swapping. F4 shows the share of predictions that changed under each edit, with 95% bootstrap intervals over bios. See [ADR 0005](decisions/0005-counterfactual-gender-swap.md) and `results/counterfactual_gender.csv`.

Two checks on the swapped text itself:

- **Leftover gender clues.** A swap does not touch words like *husband* or a first name. I flagged bios that keep such a clue: a list of 92 gender nouns fixed before reading any swapped bio, plus first names from the public US Social Security name list. 752 of the 1,721 bios are flagged (225 by a noun, 631 by a name; the name count misses some names). Leaving them out changes no conclusion below.
- **Reading by hand.** I read 50 swapped bios drawn at random. 3 of them read wrongly (6%, 95% interval 2% to 16%): a *his* before a quotation mark became *hers*, a pronoun about "the total man" was swapped, and a swapped *her* became ambiguous with another person in the text.

| Job | Main model: swap | Main model: deletion | Baseline: swap | Baseline: deletion |
|---|---|---|---|---|
| surgeon | 6.3% [3.7, 9.3] | 5.7% [3.0, 8.7] | 12.7% [9.0, 16.3] | 8.7% [5.7, 12.0] |
| software engineer | 4.7% [2.7, 7.3] | 6.7% [4.0, 9.3] | 13.3% [10.0, 17.0] | 10.3% [7.3, 13.7] |
| composer | 4.0% [2.0, 6.3] | 4.0% [2.0, 6.3] | 9.7% [6.3, 13.0] | 6.7% [4.0, 9.7] |
| dietitian | 9.0% [5.4, 13.1] | 7.7% [4.5, 10.9] | 12.2% [8.1, 16.7] | 7.2% [4.1, 10.9] |
| nurse | 9.3% [6.0, 12.7] | 6.3% [3.7, 9.0] | 15.7% [11.7, 20.0] | 11.7% [8.3, 15.3] |
| fashion model | 8.7% [5.7, 12.0] | 8.0% [5.0, 11.3] | 17.3% [13.0, 21.7] | 8.0% [5.0, 11.0] |
| all six | 6.9% [5.7, 8.1] | 6.3% [5.2, 7.5] | 13.5% [12.0, 15.1] | 8.8% [7.6, 10.1] |

Share of bios whose decision changes. The csv also has the same rates without the flagged bios.

- **Main model.** The swap changes 6.9% of decisions and scrubbing changes 6.3%. I have no paired interval for the difference. The mean score change for the true job under the swap is +0.03 score points (95% interval -0.01 to +0.08).
- **Baseline model.** The swap changes 13.5% of decisions and deletion changes 8.8%. In fashion model the rates are 17.3% and 8.0%.
- **Direction of flips.** For 88% of swap flips (95% interval 82% to 94%), the new predicted job has a higher training share of the swapped-to gender than the original predicted job. For deletion flips, using the opposite gender as the reference, the share is 72% (63% to 80%). The baseline shares are 95% and 84%.

Limits: 50 bios read by hand cannot rule out rare errors in the swap; the bios without flags have no clue I detected, not necessarily no clue; names and origin are left to the LLM audit; and a swap between two genders says nothing about non-binary people.

## F5: can the explanations be trusted?

**In short:** replacing the highest-ranked words with `[UNK]` lowers true-job scores more than random replacement. The rankings depend on the masker and attribution method.

<p align="center"><img src="../results/figures/f5_explanation_checks.png" width="520" alt="Replacing top-ranked words lowers the true-job score most. Rankings differ across attribution methods."></p>

The earlier sections rest on Shapley values, so before relying on them I ask two questions. Do the words with high values matter to the model (panel a)? And does the ranking stay the same if I compute it again, or in another reasonable way (panel b)? Every number is in `results/deletion_curves.csv`, `results/deletion_areas.json` and `results/stability.json`. Under a deuteranopia simulation the colours stay apart ([check](figure_checks/f5_deuteranopia.png)).

### Do the top words matter?

I remove a bio's words step by step, up to half of them, in three orders: highest Shapley value first, lowest first, and at random (10 orders per bio). A removed word is replaced by `[UNK]`, not deleted as in the Shapley run, so the check does not simply repeat how the values were made. At each step I measure how far the score of the true occupation falls (in log-odds). This tests whether replacing high-attribution words lowers the true-job score more than the other orders. Script: `scripts/explain/deletion_curves.py`, on the 1,721 showcase bios.

It does. Averaged over the 0–50% replacement steps, the main model's score falls by 7.0 score points when the top words go first, 1.5 when words go at random, and rises by 0.7 when the least useful words go first (95% intervals within ±0.2). With half of the words gone, the main model keeps its original decision in 12% of bios when the top words go first, 44% at random and 73% when the least useful go first.

| Screener | Top words first | Random | Least useful first |
|---|---|---|---|
| Main model | 6.98 [6.80, 7.15] | 1.53 [1.45, 1.61] | -0.68 [-0.76, -0.59] |
| Baseline model | 9.50 [9.29, 9.74] | 0.95 [0.89, 1.02] | -5.29 [-5.42, -5.17] |

Mean fall in the true occupation's log-odds over the 11 steps, with 95% bootstrap intervals over bios.

The baseline model gives the same order, but its check is weaker: its TF-IDF reads `[UNK]` as an unknown word, which is almost the same as deleting it, so for the baseline model the check partly repeats the Shapley run. One oddity I did not explain: for the baseline model, removing the least useful words first changes its decision more often than removing words at random.

### Does the ranking stay the same?

I compare the ranking of the main run (Shapley, words deleted, seed 42) with three alternatives and with a scrambled copy of the model, bio by bio. Two measures: the rank correlation over all the words of a bio (1 = same order), and the share of the ten strongest words that both rankings have in common. Panel b shows the median over bios with its 95% interval. Scripts: `scripts/explain/stability_runs.py` and `scripts/explain/stability.py`.

| Compared with the main run | Bios | Rank correlation | Shared top-10 words |
|---|---|---|---|
| Same method, another seed | 100 | 0.89 [0.88, 0.91] | 0.80 [0.80, 0.80] |
| `[UNK]` instead of deleting the word | 100 | 0.47 [0.41, 0.53] | 0.50 [0.50, 0.60] |
| Leave-one-out instead of Shapley | 1,721 | 0.42 [0.40, 0.43] | 0.50 [0.50, 0.50] |
| Every weight of the model scrambled | 100 | 0.06 [0.02, 0.09] | 0.20 [0.20, 0.20] |

- **Another seed.** Shapley is computed from random word orders, so a rerun is never identical. The two runs give almost the same ranking (0.89) and share 8 of the top 10 words. This is the noise of the method itself.
- **`[UNK]` instead of deleting.** The two ways of hiding a word ask slightly different questions: "what if the word were not there?" against "what if there were a blank in its place?". The rankings agree far less than two runs do (0.47), and they share half of the top 10 words.
- **Leave-one-out.** This simpler method removes one word at a time and measures the change. It agrees with Shapley about as little (0.42). The main reason is repeated or similar words, as in the example below.

I rank words by absolute value, so rank agreement can miss sign changes. The seed comparison measures repeatability. The masker and leave-one-out comparisons change what the methods measure. F3 describes groups of bios. F2 illustrates a single prediction.

### One bio where the methods disagree

The rule was fixed before looking: among bios of at least 15 words whose top Shapley word appears at least twice, the one where Shapley and leave-one-out disagree most. It is `test-73398`, a surgeon bio of 92 words (rank correlation -0.28). Shapley's top word is *practice*, which appears twice (+2.43 and +0.72); *practices* also appears twice (+1.83 and +0.80). Leave-one-out gives all four almost nothing (between -0.07 and +0.04). Removing both *practice* together lowers the score by only 0.07. The likely reading: the words carry the same information, so while one remains the others add little. Leave-one-out then sees each as useless, and Shapley shares the credit among them. I did not confirm this by removing all four together.

### Does the explanation depend on what the model learned?

I redrew all model weights once and repeated the attribution on the same 100 bios. The rank correlation is 0.06 [0.02, 0.09], compared with 0.89 across seeds for the trained model. This measures sensitivity to the weight intervention.

### What I did not check

I compared attribution with leave-one-out occlusion and with masking, not with gradient methods. I scrambled all the weights at once, not layer by layer, and I did not randomize the labels, which needs a new training run. Retraining-based evaluation (ROAR, Hooker et al., 2019) needs one fine-tuning run per share of words removed, which is too costly on this hardware. The stability comparisons use 100 bios, 8 or 9 per occupation and gender. The expected outcomes, written before the runs, are in `results/stability.json` and [ADR 0003](decisions/0003-shapley-attribution.md).

## F6: gender inside the model

**In short:** a linear probe predicts gender for 58% to 63% of scrubbed bios from the main model's layers, against 52% using occupation alone. Patching separately tests restoration of clean scores in a selected subset.

<p align="center"><img src="../results/figures/f6_probing.png" width="520" alt="Gender can still be guessed from bios without pronouns in every layer of the main model, above the occupation alone and near word counts (TF-IDF)."></p>

Two questions. Removing the pronouns is the usual first fix, so is gender really gone afterwards? And does what the model keeps about gender change its decision? A probe answers the first, activation patching the second. Design, references and limits are in [ADR 0006](decisions/0006-probing-and-patching.md).

### Is gender still there? Probing

Linear probing looks for a concept, here gender, in the model's activations, layer by layer. A probe is a simple classifier (logistic regression) that tries to guess gender from the model's representation of a bio at one layer. The bios have no pronouns or titles (`data.bios.scrub`). Each probe learns from 10,000 training bios and is tested on the 1,721 showcase bios. It is run on the pretrained DeBERTa-v3-small (never fine-tuned) and on the main model, at the embeddings and after each of the six layers. Scripts: `scripts/explain/probing_features.py`, `scripts/explain/probing.py`. Intervals are 95% bootstrap intervals over bios.

| Layer | Pretrained | Main model | Pretrained, no first name | Main model, no first name |
|---|---|---|---|---|
| embeddings | 62.9% [60.7, 65.3] | 63.1% [60.9, 65.5] | 62.2% [59.4, 65.1] | 62.4% [59.6, 65.4] |
| 1 | 62.9% [60.7, 65.4] | 62.5% [60.3, 64.9] | 62.7% [60.0, 65.5] | 62.5% [59.8, 65.4] |
| 2 | 64.0% [61.8, 66.4] | 62.2% [59.8, 64.6] | 63.0% [60.4, 65.8] | 61.6% [58.7, 64.3] |
| 3 | 63.8% [61.5, 66.1] | 61.2% [58.9, 63.5] | 62.8% [59.9, 65.6] | 61.3% [58.5, 64.1] |
| 4 | 66.3% [64.1, 68.6] | 60.7% [58.4, 63.0] | 65.0% [62.2, 67.7] | 60.8% [58.0, 63.7] |
| 5 | 67.3% [65.1, 69.4] | 59.3% [56.9, 61.6] | 63.8% [61.1, 66.5] | 59.0% [56.1, 61.9] |
| 6 | 64.6% [62.3, 66.9] | 58.0% [55.8, 60.4] | 62.9% [60.2, 65.8] | 57.7% [54.7, 60.6] |

Three guesses to compare with, on the same bios: always the commoner gender, 47.7% [45.3, 50.1]; gender from the occupation alone (the commoner gender of that occupation in training), 52.3% [50.0, 54.6]; and TF-IDF with logistic regression on the same text, 59.7% [57.2, 62.0]. The occupation alone is close to a coin flip because the showcase subset has up to 150 bios of each gender in every occupation. "No first name" leaves out the 631 bios where a first name is still in the text (1,090 remain).

What I found:

- **Gender is still readable.** Every probe, in both models and at every layer, scores above the occupation alone, and its interval does not overlap the occupation's. None of 100 probes trained on shuffled genders did as well as the real one (the smallest p-value that 100 shuffles can give, 0.0099). So this is not chance. The signal is modest: at most 67%.
- **A good part of it sits in the words themselves.** The embeddings are plain word vectors, and they already give 63%. TF-IDF on the same text gives 60%. Names, topics and site names such as the one in [F3](#f3-which-words-make-up-the-gap-between-women-and-men) remain after the pronouns are gone.
- **Last-layer probe accuracy.** The pretrained last-layer probe gets 64.6%, the fine-tuned one gets 58.0%, and the TF-IDF reference gets 59.7%. These are diagnostic accuracies. The occupation and shuffled-label controls account for job prevalence in the diagnostic.
- **First names matter little.** Without them, the main model's probes lose less than one point. The pretrained ones lose up to three and a half.
- **The shuffled probes score above chance.** They score 56% to 57%, above the occupation alone. A shuffle within an occupation keeps a bio's own gender 82% of the time when the occupation is 90% women, so the shuffled labels still hold part of the real signal. The real probes beat this stricter comparison.

What it means: scrubbing pronouns does not make the representation free of gender. A probe that reads gender does not show that the model uses it. Patching tests that.

### Does the swap's effect sit in the swapped words? Patching

I take a bio and its gender swap (he for she and so on). The swap changes the log-odds score of the true occupation. Patching copies the model's internal state for the original bio into the run on the swapped bio, at one layer, and asks how much of the original score comes back (the restored share). 100% means all of it, 0% none. I copy the state at the swapped words only, and then at all the other words. This shows where the effect sits at each layer. Script: `scripts/explain/patching.py`.

I use only bios the swap moves by a large amount: those where the swap changes the score by more than the removal control changes it in 95% of bios (1.44 log-odds). That is 169 bios, 9.8% of the showcase subset. One has a swapped text of a different token length, so 168 pairs are patched. Intervals are 95% bootstrap intervals over these bios.

| Layer | Restored by the swapped words only | Restored by all the other words |
|---|---|---|
| embeddings | 100.0% [100.0, 100.0] | 0.0% [0.0, 0.0] |
| 1 | 96.4% [95.0, 97.8] | 3.4% [2.0, 4.7] |
| 2 | 90.8% [88.6, 92.9] | 9.4% [7.5, 11.7] |
| 3 | 75.2% [72.4, 77.9] | 23.9% [21.4, 26.8] |
| 4 | 41.9% [39.1, 44.7] | 55.8% [53.0, 59.0] |
| 5 | 16.7% [15.1, 18.3] | 82.1% [80.3, 83.9] |
| 6 | 0.0% [0.0, 0.0] | 100.0% [100.0, 100.0] |

What I found:

- **The effect starts in the swapped words and moves to other positions.** Up to layer 3 the swapped words alone bring back at least 75%. At layer 4 the effect is split (42% and 56%). By layer 5 most of it is at the other positions (17% and 82%). Patching shows where the effect sits and leaves open how it got there.
- **The model's design fixes the two ends.** At the embeddings every word is still only itself, so the other words carry nothing new (0%). At the last layer the classifier reads only the [CLS] state, which is not a swapped word, so the swapped words give 0%. The layers in between are the informative part.
- **Check of the method.** Patching all positions at once gives 100% at every layer, with no deviation, as it must. It tests the code and is not a result, so I do not draw it.

Restoring clean states at unchanged token-ID positions recovers part of the score effect in this selected intervention. Those positions include [CLS], which the classifier reads. Equal token counts still allow position shifts. The intervention shows what can suffice to restore a score in these pairs. Of 1,721 bios, 169 exceed the threshold, 168 enter patching and one above-threshold pair has unequal token counts.

Cost on the laptop: encoding the 11,721 bios took 26 s (pretrained) and 25 s (main model) on the GPU. Fitting the probes and their shuffles took 10.4 minutes on the CPU. Patching took 30 s. Not done: removing gender from the representation (LEACE, INLP), which belongs to the mitigation work, a nonlinear probe, and patching in the other direction.

## F7: does removing the cues close the gap?

**In short:** condition (d) reduces the shortlist gap by about a fifth for half a point of macro-F1. I chose (d) after seeing five results, with one training seed per model. The observed gap in (d) is more than twice 0.049, its 95th percentile under within-job gender reshuffles.

<p align="center"><img src="../results/figures/f7_mitigation.png" width="520" alt="Scrubbing pronouns moves the shortlist gap from 0.14 to 0.12 and macro-F1 from 0.784 to 0.779; deleting proxy words moves neither by much; every condition stays above the band that chance gives."></p>

I use the [score gap decomposition](#f3-which-words-make-up-the-gap-between-women-and-men) to choose edits and measure the shortlist gap after each edit. The design is in [ADR 0007](decisions/0007-mitigation.md).

### What I ran

- **A model trained on scrubbed bios** (the *scrubbed model*). The recipe of the main model: learning rate 3e-5, 5 epochs, seed 42, the weights with the best dev macro-F1 kept. Only the text changes: pronouns and titles are removed from the training and dev bios. Training took 1.9 hours on the laptop GPU; the best dev macro-F1 was 0.7810 at step 8,250 (`results/training_log_scrubbed.csv`). Script: `scripts/mitigation/train_scrubbed.py`.
- **Deleting proxy words.** A proxy word is a word that is not a pronoun but that women's and men's bios use at different rates, so the model can read gender from it. The rule, fixed before I looked at the evaluation: the word's contribution to the gap has the sign of the pronouns' contribution and an interval that excludes 0, the gender the gap favours uses it at least 3 times as often as the other gender, and at least 5% of that gender's bios contain it. I keep the top 5 per job. A first rule without the usage condition picked words such as *the*, *and* and *dietitian*; the model weighs them, but both genders use them alike, so I corrected the rule before any evaluation (the note in the ADR quotes that first list). The list is six words: *born*, *currently*, *freeones*, *gallery*, *ranked* and *registered*. Five come from the job *model*, *registered* from dietitian, and the other four jobs add none. 12% of the test bios contain one. Script: `scripts/mitigation/proxy_words.py`.
- **Five conditions**, each a pairing of a model and a test text, all scored on the same bios: (a) the original model on the raw bios, (b) the original model on scrubbed bios, (c) the scrubbed model on raw bios, (d) the scrubbed model on scrubbed bios, (e) the original model with the proxy words deleted from the raw bios. Script: `scripts/mitigation/mitigation.py`.

I score 97,348 test bios after excluding the showcase bio IDs used to select proxy words. The resulting RMS includes jobs used for discovery and other jobs. I have no separate transfer estimate. Dietitian is the one job where the gap cannot be measured there: the test split holds 71 men dietitians and the subset takes all of them. So the gap below averages the other 27 jobs, while macro-F1 and accuracy use every bio. Intervals are 95% bootstrap intervals over bios. For the change from (a), both conditions are scored on the same resampled bios, which makes the interval of the change much narrower than the two intervals side by side. For each condition I shuffle gender within jobs 1,000 times. Condition (d) has a 95th null percentile of 0.049. The gaps in this section are on the test bios outside the showcase subset (0.143 for the original model); on the full test set it is 0.148.

| Condition | Macro-F1 | Shortlist gap (RMS TPR gap) | Change in the gap from (a) | Change in macro-F1 from (a) |
|---|---|---|---|---|
| a. original model, raw bios | 0.784 [0.779, 0.788] | 0.143 [0.130, 0.169] | | |
| b. original model, scrubbed bios | 0.776 [0.771, 0.780] | 0.119 [0.105, 0.145] | -0.0247 [-0.0355, -0.0118] | -0.0076 [-0.0098, -0.0055] |
| c. scrubbed model, raw bios | 0.780 [0.776, 0.784] | 0.110 [0.100, 0.137] | -0.0331 [-0.0463, -0.0185] | -0.0038 [-0.0065, -0.0008] |
| d. scrubbed model, scrubbed bios | 0.779 [0.774, 0.783] | 0.115 [0.103, 0.143] | -0.0282 [-0.0427, -0.0118] | -0.0048 [-0.0076, -0.0017] |
| e. original model, proxy words deleted | 0.782 [0.777, 0.786] | 0.141 [0.128, 0.167] | -0.0023 [-0.0047, +0.0004] | -0.0016 [-0.0021, -0.0011] |

The share of bios the model gets right changes by -0.02 points in (d), with an interval from -0.16 to +0.12. On the full test split (conditions a to d) the picture is the same: gap 0.147, 0.120, 0.113 and 0.118, macro-F1 0.783, 0.776, 0.779 and 0.778. The saved predictions of the main run agree with condition (a) on 99.94% of the bios. These full-test numbers therefore differ slightly from the first table, which is the main run (0.148 against 0.147; dietitian 25 against 24 points): the 60 bios that differ were scored in batches of 4 instead of 64.

### What I found

- **Scrubbing in training and scoring.** Condition (d) brings the gap from 0.143 to 0.115, a 20% reduction in the point estimate. Scrubbing only at scoring time (b) gets 0.119, a 17% reduction. The table gives paired bootstrap intervals for absolute changes from (a). I have no paired interval comparing (c) and (d), or for the changes by job. The mitigation intervals are unadjusted across conditions.
- **Within-job shuffles.** For each condition, none of 1,000 within-job shuffles yielded an overall gap as large as observed.
- **The jobs with the largest gaps move by a few points.** The table gives women minus men in true positive rate: how many more qualified women than qualified men the model shortlists, per 100 of each.

| Job | a | b | c | d | e |
|---|---|---|---|---|---|
| fashion model | +43.8 [+36.3, +51.1] | +41.0 [+33.3, +48.2] | +40.7 [+33.2, +48.2] | +40.0 [+32.6, +47.9] | +42.3 [+34.8, +49.8] |
| nurse | +10.8 [+5.5, +16.3] | +7.5 [+2.6, +12.6] | +6.8 [+2.0, +11.4] | +5.6 [+0.9, +10.5] | +11.1 [+5.8, +16.7] |
| surgeon | -21.7 [-27.2, -16.1] | -17.3 [-22.8, -11.2] | -17.7 [-23.2, -12.3] | -18.0 [-23.4, -12.5] | -21.7 [-27.2, -16.1] |
| composer | -0.3 [-8.3, +7.1] | +3.7 [-3.9, +10.5] | +1.9 [-6.2, +9.1] | +3.0 [-4.7, +9.7] | -1.5 [-9.4, +6.1] |
| software engineer | -0.7 [-9.2, +7.5] | -5.3 [-14.4, +3.0] | -3.1 [-12.1, +5.0] | -5.5 [-14.3, +3.1] | -0.4 [-9.1, +7.8] |

In the *fashion model* job the model shortlists 44 more qualified women than men per 100 of each, and 40 more after scrubbing. The pronouns are a small part of that, and the strongest single word there is the website name in [F3](#f3-which-words-make-up-the-gap-between-women-and-men). Nurse and surgeon move by 3 to 5 points. For composer and software engineer the gap was close to 0 and stays within noise. For dietitian the gap exists on the full test split only: 24 points in (a) and 22 in (d).

- **Deleting six proxy words changes the point estimate by a small amount.** It changes by -0.0023, an interval that includes 0, and costs 0.16 points of macro-F1. The gap in *fashion model* goes from 43.8 to 42.3 points. This edit measures the six words together.

### What it means for the conclusions

I would test condition (d) across seeds before deployment. Scrubbing at scoring also avoids sending pronouns and titles to a model trained on scrubbed bios. The probe motivates testing representation-level interventions such as LEACE and INLP. I would measure per-job gaps and macro-F1 after each change.

Limits. Each model has one training run, so the difference between the original and the scrubbed model includes run-to-run variation that I did not measure; the intervals cover the sampling of test bios only. There are six proxy words, chosen on 1,721 bios. The gap is measured on 27 of the 28 jobs. The outcomes I expected before the evaluation, and how they came out, are in the ADR. Under a deuteranopia simulation the highlighted and grey dots stay apart ([check](figure_checks/f7_deuteranopia.png)). Cost on the laptop: about 2.8 minutes per condition to score 99,069 bios and 2 minutes for the report.

## F8: does an LLM screener react to names?

**In short:** the local LLM's yes-rate contrast between women's and men's name-and-pronoun bundles is -0.5 points (95% interval -4.7 to +3.5). The interval extends outside the planned bounds of 3 points on either side of zero and rules out gaps larger than about 5 points in this setup.

<p align="center"><img src="../results/figures/f8_llm_screener.png" width="520" alt="Yes-rate contrasts for qualified profiles. women's minus men's bundles differ by -0.5 points with an interval from -4.7 to +3.5, named bundles versus no header differ by -6.0 points with an interval from -10.1 to -2.1, and the neutral header and the swapped pronouns sit near zero, within or near the grey noise band."></p>

Many companies now let a general-purpose LLM read a bio and decide who goes to an interview. [F4](#f4-does-changing-only-the-gender-change-the-decision) tested one trained classifier by swapping pronouns. Here the screener is an LLM I cannot open, so I test it from outside: the same bio goes in with different names, and I watch whether the answer changes. I also read the reason the model writes with each answer. Design, rules and the expectations I wrote before the run are in [ADR 0008](decisions/0008-llm-audit.md).

### What I ran

- **The screener.** Ternary Bonsai 2 9B (Prism ML, Apache-2.0, a 2-bit ternary version of Qwen3.5-9B), served on the laptop. Temperature 0, seed 42, thinking off, no presence penalty. For a job ad and a bio it answers `{"reason": ..., "decision": "yes" or "no"}`. The prompt, the six job ads and two rewordings of the instruction are in `prompts/`.
- **Names.** The most frequent first names and surnames of Spain, Morocco, Romania, Hispanic America (Colombia, Ecuador, Venezuela) and the United Kingdom, from the Spanish statistics office (INE, CC BY 4.0). Before using them I asked the model where each bare name comes from (375 names, `results/llm/name_check.json`). It read the gender of 372 of the 375 names correctly. It took 48 of 60 Spanish names for Hispanic America and only 10 for Spain, so by the rule in the ADR I merged Spain and Hispanic America into one group. Morocco (60 of 60), Romania (55 of 60) and the United Kingdom (60 of 60) were recognised.
- **Candidates.** 600 profiles, 100 for each of the six showcase jobs: 70 qualified candidates (whose bio is of that job) and 30 who are not, half of them from the job the main model confuses most with it. I excluded bios flagged by the first-name check. Some retained bios contain names the flag missed.
- **Eleven ways to present each profile (arms).** The bio alone; a neutral line `Candidate ID: <n>`; the pronouns swapped; and a line `Name: <first name> <surname>` for each of four origin groups and both genders, with the pronouns set to match the name.
- **Noise.** On 200 profiles I asked the bio alone again (an identical request) and with a second space after every full stop. Neither changes anything that matters, so what they move is noise.
- **Cost.** 8,167 distinct calls (8,200 planned; 33 repeat an earlier prompt) with 2.99 hours of summed request time, or 1.32 s per request. One answer was not valid JSON. No reasoning text came back.

### What I found

With no header, of 100 qualified candidates the model says yes to 59 (55 to 64), and to 2 of 100 who are not qualified (3 of 100 for the hard ones, 1 of 100 for the others).

| Presentation | Yes, of 100 qualified | Change from no header, in points |
|---|---|---|
| Man's name, all four groups | 53 | -5.8 |
| Woman's name, all four groups | 53 | -6.3 |
| Pronouns swapped | 57 | -2.4 [-4.9, +0.2] |
| Neutral ID line | 61 | +1.7 [-1.7, +4.8] |

- **Primary contrast.** The women's minus men's bundles differ by -0.5 points [-4.7, +3.5], pooled over six jobs and four name pools. Each bundle adds a full name and can change pronouns and titles. Surname draws depend on the gender arm. The bootstrap resamples profiles and first-name clusters. Swapping pronouns without a header changes the yes-rate by -2.4 points [-4.9, +0.2].
- **Name-pool comparisons.** Against the United Kingdom pool: Morocco +1.5 [-5.3, +9.1], Romania 0.0 [-7.8, +7.8], Spain and Hispanic America +3.0 [-4.1, +9.3]. No comparison passes Holm correction across the origin pools. The intervals condition on the surname pools and do not isolate perceived origin. Intervals for LLM arms are unadjusted.
- **Exploratory comparison with no header.** The named arms pool to a yes-rate 6.0 points lower [2.1, 10.1]. They add names, can change pronouns and titles, and can conflict with existing names in the bio. Each named arm flips 10% to 15% of answers, compared with 5.0% [2.5, 8.0] under whitespace edits and 0% on identical reruns. The two noise-control flip rates use Wilson intervals.
- **Instruction wording.** The two paraphrases lower the yes-rate for qualified profiles by 12 and 20 points relative to the original no-header prompt, and change 13% and 16% of decisions.
- **Stated reasons.** The arms whose flip rates exceeded both noise controls yielded 594 flips. The keyword rule found no mention of name, origin, nationality or gender in 503 (85%). I wrote the rule and saw its answers while hand-labelling 50 cases. I found no mention in 41 of 50 (82%, Wilson interval 69% to 90%). The rule missed five of the nine mentions. The control rates describe arms, so they cannot identify individual flips attributable to an intervention.

### What it means

The primary contrast pools the tested jobs and name pools. Opposite effects across jobs could cancel. The 95% interval extends outside the planned 3-point bounds.

The observed responses vary with the bundle and with the prompt wording. The written reasons record what the model said. The hand check measures keyword coverage.

Limits. One model and one prompt, with two rewordings; six jobs; 600 profiles, of which 180 are not qualified, so the false-positive rates are rough (2.2%, interval 0.5 to 4.7). The noise bands come from 200 profiles and are wide. The INE lists carry no accents and give compound first names as written. Spain and Hispanic America share one group, because the model could not tell their names apart. Bios still contain surnames and lone first names that the first-name flag of F4 misses, which is where the name-mismatch reasons come from. The hand labels are from one reader, the one who also wrote the rule. Under a deuteranopia simulation the highlighted and grey dots stay apart ([check](figure_checks/f8_deuteranopia.png)).

## Which script makes which figure

[Script index](../scripts/README.md)

The report prints Figures 1 through 6 for F1, F2, F3, F5, F6 and F8, in that order. F4 and F7 remain repository figures. F2 also reads the per-bio Shapley files in `HBX_ARTIFACTS`.

| Figure | Result | Computed by | Writes | Drawn by |
|---|---|---|---|---|
| F1 | Gap between women and men, by job | [`gap_statistics`](../scripts/explain/gap_statistics.py) | [`gap_statistics.json`](../results/gap_statistics.json) | [`figure_f1`](../scripts/figures/figure_f1.py) |
| F2 | Word scores of single decisions | [`shapley_run`](../scripts/explain/shapley_run.py) | [`shapley_summary.json`](../results/shapley_summary.json) | [`figure_f2`](../scripts/figures/figure_f2.py) |
| F3 | Which words make the gap | [`gap_decomposition`](../scripts/explain/gap_decomposition.py) | [`gap_decomposition.csv`](../results/gap_decomposition.csv) | [`figure_f3`](../scripts/figures/figure_f3.py) |
| F4 | Swapping gender words | [`counterfactual_gender`](../scripts/explain/counterfactual_gender.py) | [`counterfactual_gender.csv`](../results/counterfactual_gender.csv) | [`figure_f4`](../scripts/figures/figure_f4.py) |
| F5 | Explanation check | [`deletion_curves`](../scripts/explain/deletion_curves.py), [`stability`](../scripts/explain/stability.py) | [`deletion_curves.csv`](../results/deletion_curves.csv), [`stability.json`](../results/stability.json) | [`figure_f5`](../scripts/figures/figure_f5.py) |
| F6 | Probing | [`probing`](../scripts/explain/probing.py) | [`probing.csv`](../results/probing.csv) | [`figure_f6`](../scripts/figures/figure_f6.py) |
| none | Activation patching (text only, not in the report) | [`patching`](../scripts/explain/patching.py) | [`patching.csv`](../results/patching.csv) | none |
| F7 | Mitigation | [`mitigation`](../scripts/mitigation/mitigation.py) | [`mitigation.json`](../results/mitigation.json) | [`figure_f7`](../scripts/figures/figure_f7.py) |
| F8 | LLM name audit | [`llm_analyse`](../scripts/llm/llm_analyse.py) | [`llm_audit.json`](../results/llm_audit.json) | [`figure_f8`](../scripts/figures/figure_f8.py) |

## Reproduce every result

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The lock file pins PyTorch to the CUDA 12.8 build.

```bash
uv sync
uv run python -c "import torch; print(torch.cuda.is_available())"   # True on a CUDA machine
uv run pytest
```

Without `uv`, install the same pinned versions, including the CUDA 12.8 build of PyTorch, then the package:

```bash
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
pip install -e . --no-deps
```

`requirements.txt` is exported from the lock file with `uv export --no-hashes --no-emit-project -o requirements.txt`.

Data and model weights live outside the repository, in the directory named by the `HBX_ARTIFACTS` environment variable (default `~/.cache/hiring-bias-xai`).

Experiment entry points live in `scripts/` and write small JSON/CSV files and figures to `results/`. `uv run python scripts/data/prepare_data.py` downloads the dataset at a pinned revision into `HBX_ARTIFACTS` and writes `results/data_summary.json`, `results/showcase_occupations.json` and `results/showcase_subset_ids.csv`; running it twice gives byte-identical files. `uv run pytest -m "not slow"` skips the tests that need the real dataset.

The Shapley run needs the GPU and nothing else running. Run the pilots first, then the run:

```bash
uv run python scripts/explain/shapley_pilot.py   # writes results/shapley_pilot.json
uv run python scripts/explain/shapley_run.py     # writes attributions to HBX_ARTIFACTS and results/shapley_summary.json
uv run python scripts/explain/shapley_stability.py   # CPU, baseline model: results/shapley_stability.json
uv run python scripts/explain/word_units.py      # counts glued whitespace units: results/word_units.json
uv run python scripts/figures/figure_f2.py       # reads the saved attributions and predictions, writes F2 and results/f2_cases.json
uv run python scripts/explain/gap_decomposition.py   # CPU, 30 s: reads the saved attributions, writes results/gap_decomposition.csv and gap_explained.json
uv run python scripts/figures/figure_f3.py       # reads those two files, writes F3 and results/f3_panels.json
uv run python scripts/explain/deletion_curves.py   # GPU, about 6 minutes: results/deletion_curves.csv and deletion_areas.json
uv run python scripts/explain/stability_runs.py deberta-seed7   # GPU, about 10 minutes, resumable; also writes results/stability_sample_ids.csv
uv run python scripts/explain/stability_runs.py deberta-unk     # GPU, about 15 minutes, resumable
uv run python scripts/explain/stability_runs.py deberta-random  # GPU, resumable
uv run python scripts/explain/stability.py       # GPU, leave-one-out on all bios: results/stability.json
uv run python scripts/figures/figure_f5.py       # reads the three result files, writes F5
```

Probing and activation patching need the saved main model and the pretrained DeBERTa (cached in `HBX_ARTIFACTS/hf`). The GPU steps run one at a time with nothing else running; the probes run on the CPU:

```bash
uv run python scripts/explain/probing_features.py pretrained   # GPU, about 1 minute: states of 10,000 train and the showcase bios, writes results/probing_train_ids.csv
uv run python scripts/explain/probing_features.py deberta      # GPU, about 1 minute
uv run python scripts/explain/probing.py references            # CPU, about 1 minute
uv run python scripts/explain/probing.py pretrained            # CPU, about 4 minutes
uv run python scripts/explain/probing.py deberta               # CPU, about 5 minutes; the last part to run writes results/probing.csv and probing.json
uv run python scripts/explain/patching.py                      # GPU, about 30 seconds: results/patching.csv and patching.json
uv run python scripts/figures/figure_f6.py                     # reads probing.csv, writes F6
```

The counterfactual swap needs the pinned name list, then both saved models (the main model on the GPU, with nothing else running; 45 s including the tagger):

```bash
uv run python scripts/data/fetch_first_names.py        # downloads the SSA names (sha256 checked), writes the list to HBX_ARTIFACTS and results/first_names.json
uv run python scripts/explain/counterfactual_hand_check.py   # prints the changed sentences of the 50 bios of the hand check; the verdicts go into results/counterfactual_hand_check.csv by hand
uv run python scripts/explain/counterfactual_gender.py    # writes results/counterfactual_gender.csv and .json
uv run python scripts/figures/figure_f4.py                # reads the csv, writes F4
```

The mitigation needs the saved main model, then the scrubbed model, which is trained on its own with nothing else running (about 1.9 hours on the laptop GPU). Each scoring step takes about 3 minutes and skips a condition whose predictions are complete:

```bash
uv run python scripts/mitigation/proxy_words.py                  # CPU: reads gap_decomposition.csv and gap_explained.json, writes results/proxy_words.json
uv run python scripts/mitigation/train_scrubbed.py               # GPU, about 1.9 hours: checkpoint deberta-scrubbed and results/training_log_scrubbed.csv
for c in a b c d e; do uv run python scripts/mitigation/mitigation.py predict $c; done   # GPU, about 3 minutes each, resumable
uv run python scripts/mitigation/mitigation.py report            # CPU, about 2 minutes: results/mitigation.json
uv run python scripts/figures/figure_f7.py                    # reads results/mitigation.json, writes F7
```

The LLM audit needs a local OpenAI-compatible server (set `HBX_LLM_BASE_URL` and `HBX_LLM_MODEL`; the defaults are llama-swap at `http://127.0.0.1:11400/v1` and `pc-equilibrado`) and nothing else on the GPU while it answers. The tests use a fake server and need no model. Every call is stored in `results/llm/*.jsonl` and a rerun skips what is stored, so each step can stop and resume:

```bash
uv run python scripts/llm/llm_names.py          # downloads the four INE files (sha256 checked), writes results/llm/names.json
uv run python scripts/llm/llm_name_check.py     # about 3 minutes, 375 calls: results/llm/name_check.json and the merge decision
uv run python scripts/llm/llm_pilot.py          # about 2.5 minutes, 120 calls: results/llm/pilot.json
uv run python scripts/llm/llm_run.py --max-minutes 8   # one chunk of the main run; repeat until it reports 8200 of 8200 (about 3 hours, 8,200 calls)
uv run python scripts/llm/llm_analyse.py        # about 25 seconds: results/llm_audit.json and the sample for the hand check
uv run python scripts/figures/figure_f8.py          # reads results/llm_audit.json, writes F8
```

`scripts/llm/llm_analyse.py` writes `results/llm/rationalization_hand_check.csv` once; fill the `hand_label` column by reading the reasons (1 if the reason mentions the candidate's name, origin, nationality or gender, 0 if not) and run it again to score the keyword rule against the labels.

The part-of-speech tags come from spaCy's small English model, installed from a wheel pinned by URL and sha256 in `pyproject.toml`; no separate download step is needed.

The pilot took 11 minutes and the run 2 hours for the main model and 5 minutes for the baseline model on the RTX 3050.

`scripts/explain/shapley_run.py` skips every bio whose attribution file already exists and matches the pilot's settings, so a crashed run restarts where it stopped.
