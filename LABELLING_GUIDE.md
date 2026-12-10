# How to label the sentences

## Why you label at all
A model can only be scored against answers you trust. Your labels are those answers ("gold labels"). They do three jobs:

1. **Training data** for BiomedBERT: it learns the task from your examples.
2. **The exam** for every model: BiomedBERT, the LLM with no examples, the LLM with a few examples, and the LoRA-tuned LLM all answer the same held-out sentences, and their answers are compared with yours. Without your labels there is no F1, no calibration and no hallucination rate.
3. **The definition of the task.** Writing down how you decide hard cases (this guide) is what makes "increased" mean the same thing on row 5 and row 805.

So: label **before** you look at any model output, and **never** ask ChatGPT, Claude or any other LLM to label or "check" rows. If an LLM shapes the answer key, the comparison with the LLM is rigged.

## What you are labelling
Each row is one **(sentence, taxon, disease)** pair. The script found the taxon and the disease automatically; you judge one thing:

> **What does this sentence say about the abundance of this taxon in people (or animals) with this disease, compared with those without it?**

A sentence with three taxa becomes three rows, because the answer can differ per taxon ("lower *Roseburia* but higher *Escherichia*").

## The file
1. Copy `data/labels_todo.csv` to `data/labels.csv` and label the copy (re-running the script rewrites `labels_todo.csv`).
2. Open it in Excel, LibreOffice or Google Sheets. In Excel, save with **File > Save As > "CSV UTF-8"**, or Greek letters and accents get mangled and the checker will complain.
3. Fill only three columns. Leave `sentence`, `taxon` and `disease` as they are.

| Column | What to write |
|---|---|
| `label` | one of `increased`, `decreased`, `no_change`, `no_relation`, `skip` |
| `hedged` | `yes` if the claim is tentative ("may", "tended to", "a trend towards", "suggests"); otherwise leave blank. Only `increased`, `decreased` and `no_change` rows can be hedged: always leave it blank for `no_relation` and `skip` |
| `notes` | optional: `mouse`, `background`, `ratio`, `CD vs UC`, or why a row was hard |

4. After each session run `python scripts/prepare_sentences.py check data/labels.csv`. It lists typos in labels and counts how far you are.

## The five labels
| Label | Use it when the sentence says the taxon is... | Made-up example (taxon / disease in bold) |
|---|---|---|
| `increased` | more abundant, enriched, higher, expanded in the disease; or rises with disease activity | "**Escherichia** was enriched in **CD** patients compared with controls." |
| `decreased` | less abundant, depleted, lower, reduced in the disease; or falls with disease activity | "**Roseburia** was depleted in **UC**." |
| `no_change` | explicitly not different | "**Bacteroides** did not differ between **IBD** patients and healthy subjects." |
| `no_relation` | mentioned with the disease, but no disease-vs-healthy direction is stated for it | "We profiled **Akkermansia** in **UC** biopsies." |
| `skip` | the row is junk: the "taxon" is not a microbe (a plant, a place, a word), or the disease word means something else | "**Lycium barbarum** extract in **UC** mice" (a plant) |

## Hard cases (decide them the same way every time)
1. **Several taxa, opposite directions.** Label each row on its own. "Lower *Faecalibacterium* and *Blautia*, whereas higher *Veillonella*, in CD": two `decreased`, one `increased`.
2. **Several diseases.** "Higher in CD but not in UC": the CD row is `increased`, the UC row `no_change`.
3. **Negation.** "was not reduced", "no significant difference", "the difference was not statistically significant", "the difference was statistically insignificant" → `no_change`. Read the whole sentence before labelling.
4. **Hedging.** "may be reduced", "tended to be higher", "a trend (p = 0.07)" → label the direction **and** write `yes` in `hedged`.
5. **"Associated with" without a direction.** "*Fusobacterium* was associated with CRC" → `no_relation`. Do not fill in what you know from the literature; label only what the sentence states.
6. **Treatment effects.** "After FMT / infliximab / a probiotic, *Roseburia* increased in UC patients" → `no_relation`. The change is caused by the treatment, not by having the disease.
7. **The taxon is the treatment.** A probiotic strain or bacterial product given to patients or mice (*L. acidophilus* treated UC mice) → `no_relation`.
8. **Animal models.** DSS-colitis mice vs healthy mice: label the direction normally and write `mouse` in `notes`. Colitis mice + drug vs colitis mice without drug: rule 6, `no_relation`.
9. **Disease vs another disease.** "Higher in CD than in UC" → `no_relation`, note `CD vs UC`. The task is disease vs not-disease.
10. **Severity and activity scores.** "Positively correlated with disease activity" or with a severity score → `increased`; a negative correlation → `decreased`. Active disease compared with inactive disease or remission is rule 14, not this rule.
11. **Background claims.** "Previous studies reported depletion of *F. prausnitzii* in CD" → `decreased`, note `background`. You label what the sentence states, not whether this paper found it.
12. **Ratios.** "The Firmicutes/Bacteroidetes ratio was lower" → `no_relation` for both rows, note `ratio`. A ratio does not say which one moved.
13. **Missed taxon.** If the script missed a taxon in a sentence you care about, copy the row, change `taxon` to the exact text in the sentence, and give it a new `row_id` such as `833a`.
14. **Remission.** "*Roseburia* was associated with remission of UC", "higher in active CD than in remission", "lower in active than inactive UC" → `no_relation`. Remission or inactive disease is not the same as not having the disease, so it gives no direction.
15. **Risk.** "*Faecalibacterium* was associated with a lower risk of CD" → `decreased`; "associated with a higher risk of CD" → `increased`.
16. **"Potential" without a direction.** "*Escherichia* is a potential biomarker of CD", "potentially pathogenic *Klebsiella*" → `no_relation`. Calling a taxon a biomarker or a pathogen does not say whether it is higher or lower. If the sentence also states a direction, this rule does not apply.
17. **Causal links.** "*Bacteroides* is causally related to UC" → `no_relation`. It does not say whether the taxon is higher or lower.
18. **Prevalence.** "*Escherichia* was more prevalent in CD patients" → `increased`. "*Escherichia* was prevalent in CD patients", with no comparison → `no_relation`.
19. **Infection.** "*Clostridium difficile* infection in UC patients", "infections such as ..." → `no_relation`.
20. **Fluorescent signals.** "Fluorescent signals of *Bacteroides* increased", "the FSS of *Bacteroides* were higher" → `increased`; "... decreased", "... were lower" → `decreased`. The signal measures how much of the taxon is there.
21. **Alterations.** "Alterations in *Bacteroides* in CD" → `no_relation`. An alteration does not say which way.
22. **Intervention groups.** "*Akkermansia* in the CD intervention group" → `no_relation`. An intervention is a treatment (rule 6).

If a case fits none of these, decide, add it at the end as the next rule (23), and apply it from then on.

## Pace and a consistency check
About 800 rows at 15-20 seconds each is 3-4 hours. Do it in sessions of about 150 rows; accuracy drops when you are tired.

When you finish, wait a few days, then label a random 80 rows again without looking at your first answers (put them in `data/relabel.csv`). The agreement between your two passes (Cohen's kappa, computed in the next step) is the ceiling for the models: if you agree with yourself 90% of the time, no model can be judged more precisely than that. Reporting it is what makes the numbers credible.
