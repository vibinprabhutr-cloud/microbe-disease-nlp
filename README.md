# Extracting gut-microbe–disease findings from PubMed abstracts: BiomedBERT vs a small open LLM

**Status: steps 1-7 have run.** Labelling finished on 2026-12-09, and the models were trained and scored the same day. BiomedBERT, few-shot and LoRA were rerun on 2026-12-10 after rows 563-569 were relabelled (see Known limits of the labels). The numbers below are from the rerun; the earlier results are kept in `results/before_relabel_563-569/`. Still to do: relabelling 80 rows to measure the annotator's self-agreement.

## The idea in one paragraph
Thousands of papers report sentences like "*Roseburia* was depleted in Crohn's disease", far more than anyone can read. The companion project [crohns-microbiome-classifier](https://github.com/vibinprabhutr-cloud/crohns-microbiome-classifier) checked a short, hand-typed list of 8 known marker genera in two gut tissues of 16S data (8 x 2 = 16 checks, 15 agreed). This project trains a computer to read those sentences and answer: for this microbe and this disease, does the sentence say the microbe goes **up**, goes **down**, does **not change**, or says **nothing** about it? Two kinds of reader are built (a fine-tuned BERT model and a small open LLM), scored against hand-labelled sentences, and checked for how often each one is confidently wrong or makes things up. Both are then run over all 2,000 abstracts, and their answers for Crohn's disease are compared with the 16S results.

## Results in brief
- On 230 test sentences from 72 papers, LoRA-tuned Qwen2.5-1.5B (macro-F1 0.715) and BiomedBERT (0.694) score about the same: the gap (+0.021, 95% CI -0.114 to +0.153) is not settled with this many test papers, and neither is clearly ahead of a simple keyword rule (0.604). Both beat the LLM without fine-tuning (zero-shot 0.379, few-shot 0.488).
- Without fine-tuning, the LLM often claims more than the sentence states (a direction it does not give, the wrong direction, or invalid output): zero-shot on 64% of test rows, few-shot 44%. LoRA brings this to 21%, close to BiomedBERT's 19%.
- Over the 603 Crohn's disease sentences, Qwen LoRA gives the published direction for all 8 marker genera, and BiomedBERT for 6 of the 7 it gives a direction for. For LoRA, three genera (*Escherichia* up, *Faecalibacterium* and *Roseburia* down) stay significant after correcting for the 30 genera tested.

Full numbers are in Results at the end.

## Question
On a fixed set of hand-labelled sentences, how well does a fine-tuned domain BERT (BiomedBERT) compare with a small instruction-tuned LLM used zero-shot, few-shot and after LoRA fine-tuning? How calibrated are they, and how often does the LLM produce a taxon or direction that the sentence does not contain?

## Data
- PubMed abstracts from NCBI E-utilities. Query in `scripts/prepare_sentences.py` (gut microbiota AND IBD/Crohn's/UC/colorectal cancer/obesity MeSH terms, English, with abstract), top 2,000 by relevance, downloaded 2026-12-01 into `data/abstracts.jsonl`.
- The script splits abstracts into sentences, keeps sentences that name a taxon and a disease, and writes one row per (sentence, taxon, disease): 1,954 rows from 558 papers in `data/candidates_all.csv`.
- `data/labels_todo.csv`: whole papers sampled at random (seed 42) until 400 sentences: 786 rows, 401 sentences, 243 papers (rebuilt 2026-12-02 after adding the known-taxa list). These rows were labelled by hand into `data/labels.csv` by one annotator (the project author), following [LABELLING_GUIDE.md](LABELLING_GUIDE.md). Sampling whole papers means the train/test split can be done by paper, so no paper is in both.
- In this download almost all rows are IBD (UC and CD); colorectal cancer and obesity are rare. That is fine: the end goal is the Crohn's comparison.

## Setup
- `pip install -r requirements.txt`. Steps 4 and 5 need torch, transformers and peft (step 5's few-shot and LoRA runs need a GPU; see the Kaggle cells below); the other steps need only scikit-learn, scipy and matplotlib. Here, BiomedBERT was trained in a separate virtual environment (`.venv/`, not included) with PyTorch 2.15 CPU and transformers 4.57.6, and steps 6 and 7 ran on a plain Python without torch.
- Step 7 reads the results of the Crohn's 16S project: clone [crohns-microbiome-classifier](https://github.com/vibinprabhutr-cloud/crohns-microbiome-classifier) next to this folder as `crohns_classifier/`. Its `results/` folder is in that repository, so it does not need to be rerun.
- `data/abstracts.jsonl` (the downloaded abstracts) is not in this repository, because publisher copyright may apply to abstract text; the sentences used are in `data/candidates_all.csv` and `data/labels.csv`. `python scripts/prepare_sentences.py fetch` downloads abstracts again, but PubMed's ranking changes over time, so it may pick other papers and rewrite `candidates_all.csv` and `labels_todo.csv`. Step 7 also uses the abstracts, to resolve abbreviations such as *F. prausnitzii*.
- Trained models (`models/`, about 2 GB) are not included; steps 4 and 5 rebuild them.

## Steps
| # | Step | Status |
|---|------|--------|
| 0 | `python scripts/prepare_sentences.py --selftest` | done |
| 1 | `python scripts/prepare_sentences.py fetch` (reuses `data/abstracts.jsonl` if present) | done |
| 2 | Label the rows by hand in `data/labels.csv` following **[LABELLING_GUIDE.md](LABELLING_GUIDE.md)**; check with `python scripts/prepare_sentences.py check data/labels.csv`; a few days later, label the 80 rows of `data/relabel.csv` again without looking at the first labels | labelled 2026-12-09; the 80-row relabel is still to do |
| 3 | `python scripts/split_and_baselines.py run`: split by paper (about 70% train, 30% test); baselines: majority class and a keyword rule. `python scripts/split_and_baselines.py kappa data/relabel.csv`: self-agreement | run 2026-12-09 |
| 4 | Fine-tune BiomedBERT in plain PyTorch: entity markers around taxon and disease, AdamW, linear warm-up, early stopping on a validation fold | run 2026-12-09, rerun 2026-12-10 on a laptop CPU with 5 seeds (42-46), about 6 min per epoch; seed 43 chosen by validation (best epoch 9) |
| 5 | LLM (Qwen2.5-1.5B-Instruct): zero-shot and few-shot prompts that must return JSON; then LoRA fine-tune with PEFT on the training papers (free Kaggle GPU) | done 2026-12-09, few-shot and LoRA rerun 2026-12-10 on the corrected labels: zero-shot on a laptop CPU; few-shot and LoRA on a Kaggle T4 (bf16) |
| 6 | Evaluation on the test papers: macro-F1 with bootstrap CIs by paper; hallucination rate (output taxon or direction not supported by the sentence, or invalid JSON); calibration (ECE, reliability diagram, temperature scaling); error analysis on negated and hedged rows | done 2026-12-09, rerun 2026-12-10: `scripts/evaluate.py` |
| 7 | Run the models on `candidates_all.csv`, aggregate directions per genus for Crohn's disease, and compare with `crohns_classifier/results/marker_check.csv` and the model coefficients | run 2026-12-10 (`scripts/literature_check.py`) with BiomedBERT (seed 43), Qwen LoRA and the hand labels |

## Files
- `scripts/known_genera.txt`: taxon names taken from `crohns_classifier/data/*taxatable.txt`.
- `scripts/prepare_sentences.py`: download, sentence split, candidate rows, sampling, label checker, self-test. Standard library only. Set the `NCBI_EMAIL` / `NCBI_API_KEY` environment variables to identify yourself to NCBI; otherwise only the tool name `microbe_nlp` is sent.
- `scripts/split_and_baselines.py`: step 3 (needs scikit-learn). Writes `data/split.csv` once and then reuses it, so every model gets the same test papers; do not delete it after seeing results. `skip` rows are left out of training and scoring.
- `scripts/train_biomedbert.py`: step 4. Run it with `python scripts/train_biomedbert.py run` in an environment with torch and transformers (see Setup). Uses `microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext` (MIT licence, about 440 MB, downloaded on first run). Marks the taxon and disease with `[TAX]...[/TAX]` and `[DIS]...[/DIS]`, holds out about 1/6 of the training papers to pick the best epoch (saved once in `data/val_papers.txt`, like `split.csv`, so every machine uses the same papers), and touches the test papers only once at the end. Each run takes a seed (`run 43`; default 42), which sets the classifier's starting weights, dropout and the order of training rows, and writes `results/biomedbert_seeds/seed<N>.csv`, `seed<N>_predictions.csv` and `models/biomedbert_seed<N>/`. Because one changed training label moved the test score by 0.10 (the noisy 92-row validation score picked an earlier epoch), BiomedBERT is trained with 5 seeds (42-46). `pick` chooses the run with the best validation macro-F1 (test scores play no part), copies its predictions to `results/biomedbert_predictions.csv` for step 6, and writes `results/biomedbert.csv` with the mean, SD and range of test macro-F1 over all runs. `all` (step 7) makes the chosen model read every row of `data/candidates_all.csv`.
- `scripts/llm_classify.py`: step 5. `Qwen/Qwen2.5-1.5B-Instruct` (Apache-2.0, about 3 GB) answers each row as JSON `{"taxon": ..., "direction": ...}`. Modes: `zero` (instructions only), `few` (plus up to 2 examples per label from the training papers; no_change has only 1 training row, so 7 examples), `lora` (LoRA fine-tuning on the training papers for 3 epochs, keeping the epoch with the best validation macro-F1), `lora_all` (the LoRA model reads every row of `data/candidates_all.csv`, for step 7). The instructions are the guide's label definitions and rules 1-12 and 14-22, written into `SYSTEM` in the script: a rule added to the guide has to be added there too before rerunning. Each mode writes `results/llm_<mode>.csv` and `results/llm_<mode>_predictions.csv` (raw answer, parsed label, `invalid` if the answer is not valid JSON with one of the four labels, and a probability per label for calibration).
  - Running `few` and `lora` on Kaggle (free GPU; on a laptop CPU they take about 3.75 h and 6+ h): zip these files inside a `microbe_nlp/` folder as `kaggle_upload.zip` (not in the repository; rebuild it if any of them change): `scripts/llm_classify.py`, `train_biomedbert.py`, `split_and_baselines.py`, `prepare_sentences.py`, `known_genera.txt`, `data/labels.csv`, `data/split.csv`, `data/val_papers.txt` and `data/candidates_all.csv`. Upload it as a **private** Kaggle dataset. In a notebook with that dataset added, GPU T4 and Internet on, run these cells:
    ```
    import glob, shutil, zipfile
    hits = glob.glob("/kaggle/input/**/microbe_nlp/scripts/llm_classify.py", recursive=True)
    if hits:
        shutil.copytree(hits[0].rsplit("/scripts/", 1)[0], "/kaggle/working/microbe_nlp", dirs_exist_ok=True)
    else:  # Kaggle left the zip packed
        zipfile.ZipFile(glob.glob("/kaggle/input/**/kaggle_upload.zip", recursive=True)[0]).extractall("/kaggle/working")
    print(sorted(glob.glob("/kaggle/working/microbe_nlp/*/*")))
    ```
    ```
    !pip uninstall -y -q torchao
    !pip install -q "transformers==4.57.6" "peft==0.22.0"
    ```
    (the versions tested locally; Kaggle's own old `torchao` makes PEFT refuse to load, and nothing here uses it. Ignore pip's warnings about gradio and diffusers needing a newer huggingface-hub: neither is used.)
    ```
    !cd /kaggle/working/microbe_nlp && python scripts/llm_classify.py --selftest
    ```
    ```
    !cd /kaggle/working/microbe_nlp && python scripts/llm_classify.py few
    ```
    ```
    !cd /kaggle/working/microbe_nlp && python scripts/llm_classify.py lora
    ```
    ```
    !cd /kaggle/working/microbe_nlp && python scripts/llm_classify.py lora_all
    ```
    ```
    !cd /kaggle/working/microbe_nlp && zip -qr /kaggle/working/step5_results.zip results models/qwen_lora && ls -la /kaggle/working/step5_results.zip
    ```
    then download `step5_results.zip` from the notebook's output and unzip it in the project folder. It holds `results/llm_few*`, `results/llm_lora*` (including `llm_lora_all_predictions.csv` for step 7) and `models/qwen_lora/`. LoRA training uses gradient checkpointing so it fits in the T4's 16 GB. `zero` runs on a laptop CPU in about 2 h.
- `scripts/evaluate.py`: step 6. Run it with `python scripts/evaluate.py run` (needs scikit-learn and matplotlib, not torch). Reads the saved predictions, checks every model sat the same test rows with the same gold labels, then writes `results/evaluation_scores.csv` (macro-F1 and 95% CI from 2,000 resamples of whole test papers), `evaluation_differences.csv` (paired differences), `evaluation_unsupported.csv` (answers that claim more than the sentence states), `evaluation_calibration.csv` (ECE and NLL before and after temperature scaling fitted on the validation papers), `evaluation_subsets.csv` (negated and hedged rows) and `reliability.png`.
- `scripts/literature_check.py`: step 7. Run it with `python scripts/literature_check.py run` (needs scipy). Takes the Crohn's disease rows of `candidates_all.csv`, finds each taxon's genus (an abbreviation such as *F. prausnitzii* is resolved from the genus spelled out in the same abstract, else in any abstract), keeps the genera in the Crohn's 16S tables, gives each paper one call per genus (up, down, mixed or no change), and counts papers. For each genus, a sign test asks whether the up/down split could be a coin flip, and `bh_q` corrects that p for testing every genus at once (Benjamini-Hochberg false-discovery rate). Compares the result for each model, and for the hand labels as a reference, with the 8 marker genera (Gevers et al. 2014, and the 16S data of crohns-microbiome-classifier) and with the signs of the non-zero elastic-net coefficients. Writes `results/literature_cd_genera.csv`, `literature_vs_markers.csv` and `literature_vs_coefficients.csv`.
- `LABELLING_GUIDE.md`: label definitions and the rules for hard cases.
- `data/`: `abstracts.jsonl` (not in the repository; see Setup), `candidates_all.csv`, `labels_todo.csv`, the hand labels `labels.csv`, `relabel.csv` (80 rows to label a second time), and `split.csv` / `val_papers.txt` (the fixed test and validation papers).

## Known limits of step 1
- Taxa are found two ways: the 680 names in `scripts/known_genera.txt` (679 phylum-to-genus names from the Crohn's project's gut 16S tables, plus *Bilophila*), and a suffix rule (-bacter, -coccus, -aceae, -ella, ...) for anything else. Genera in neither are still missed (add them to the list, or add a row by hand; guide rule 13). The suffix rule catches some plants and ordinary words; such rows are labelled `skip` (none were in the labelled sample).
- Only sentences that name the disease are kept, so sentences like "patients had lower *Roseburia*" are lost.
- Sentence splitting is a regex; "et al. Name" can split wrongly.

## Known limits of the labels
- All labels come from one annotator, so the gold labels carry that person's judgement; the 80-row relabel will measure how consistent it is, not whether another reader would agree.
- Guide rules 14-22 were written down after labelling finished (2026-12-09), and rules 10 and 14 were changed then: active disease compared with inactive disease or remission is now `no_relation`, where the old rule 10 gave it a direction. The labels were not revisited, so some rows may follow the old rule 10. 21 rows mention active disease with inactive disease or remission; 8 of them have a direction.
- Rows 563-569 (all from paper 41480317, all training rows) were changed from `no_change` to `no_relation` on 2026-12-09 at 22:55, after BiomedBERT, few-shot and LoRA had been trained. Test labels did not change. Those three models were rerun on the new labels on 2026-12-10; zero-shot does not learn from labels and is not rerun. This leaves 2 `no_change` rows in the whole set (1 training, 1 validation), so the models see almost no examples of that label.

## Results
| Item | Value |
|------|-------|
| Rows labelled / papers; label counts; % skip | 786 rows / 243 papers; increased 183, decreased 139, no_change 2, no_relation 462; 0% skip; 27 hedged |
| Annotator self-agreement on 80 relabelled rows (Cohen's kappa) | not yet measured |
| Test set: rows / papers | 230 rows / 72 papers (train 556 / 171). Both no_change rows (9 before rows 563-569 were relabelled) are in the training papers, so no_change is not scored; macro-F1 is over increased, decreased, no_relation |
| Majority-class and keyword-rule macro-F1 (95% CI) | majority 0.267 (0.232-0.298); keyword rule 0.604 (0.481-0.709) |
| BiomedBERT macro-F1 (95% CI) | 0.694 (95% CI 0.576-0.825) for seed 43, the best of 5 seeds on validation (validation 0.526); accuracy 0.77. F1 per label: no_relation 0.88, increased 0.54, decreased 0.66. Never predicted no_change. Main errors: 23 no_relation and 10 decreased rows called increased. Over the 5 seeds, test macro-F1 is 0.622 on average (SD 0.074, range 0.524-0.694): the seed alone moves it by 0.17, which the CI (resampling test papers) does not include. Validation picked the seed with the best test score, but seed 44 was within 0.006 on validation |
| LLM zero-shot / few-shot / LoRA macro-F1 (95% CI) | Qwen2.5-1.5B-Instruct. Zero-shot 0.379 (95% CI 0.274-0.482; laptop CPU; F1 per label: increased 0.35, decreased 0.43, no_relation 0.35). It gives a direction to most no_relation rows: of 154, it called 75 increased, 32 decreased and 12 no_change. Few-shot 0.488 (95% CI 0.372-0.600; increased 0.31, decreased 0.47, no_relation 0.68; called 70 of 154 no_relation rows something else). Its prompt holds 7 training examples, only 1 of them no_change, since only 1 no_change row is left in the training papers. LoRA 0.715 (95% CI 0.579-0.829; increased 0.61, decreased 0.65, no_relation 0.88; called 31 of 154 no_relation rows something else); validation macro-F1 by epoch 0.508, 0.612, 0.575, so epoch 2 was kept (the score and the step 7 run are from epoch 2). LoRA was trained once, so its seed-to-seed spread is unknown. Paired differences on the same resampled papers: LoRA minus BiomedBERT +0.021 (95% CI -0.114 to +0.153; LoRA not better in 39% of resamples), BiomedBERT minus keyword rule +0.090 (-0.057 to +0.272), LoRA minus keyword rule +0.111 (-0.039 to +0.249): none of these is settled with 72 test papers. Few-shot beats zero-shot (+0.108, +0.047 to +0.170) and LoRA beats few-shot (+0.227, +0.114 to +0.346) |
| LLM hallucination rate and invalid-output rate, before and after LoRA | Answers that claim more than the sentence states (a direction on a no_relation row, the wrong direction, a taxon not in the sentence, or invalid output), of 230 test rows: Qwen zero-shot 147 (64%), few-shot 101 (44%), LoRA 49 (21%); BiomedBERT 43 (19%), keyword rule 65 (28%). Direction given on a no_relation row: zero-shot 119/154, few-shot 70/154, LoRA 31/154, BiomedBERT 25/154, keyword 50/154. Wrong direction: zero-shot 26/76, few-shot 30/76, LoRA 17/76 (BiomedBERT 18/76). Taxon not in the sentence: at most 1/230 for any Qwen run. Invalid output on test: zero-shot 2/230, few-shot and LoRA 0; LoRA gave 3 invalid answers in all 1,954 rows |
| ECE before / after temperature scaling (BiomedBERT; LLM) | Temperature fitted on the 92 validation rows. BiomedBERT 0.118 -> 0.110 (T 2.02). Qwen zero-shot 0.418 -> 0.094 (T 4.93), few-shot 0.130 -> 0.078 (T 1.48), LoRA 0.138 -> 0.108 (T 2.11). With 92 validation rows the fitted temperature is rough: in the first run it made BiomedBERT worse (0.051 -> 0.196). Reliability diagram: `results/reliability.png` |
| F1 on negated and on hedged rows | Too few test rows for F1, so accuracy: negated 9 rows (BiomedBERT 8, LoRA 6, keyword rule 3 right); hedged 5 rows (BiomedBERT 4, LoRA 3, keyword rule 3 right). Too few to compare models |
| Crohn's marker genera whose direction the literature run recovers (of 8) | From the 603 Crohn's disease sentences, one call per paper and genus. Qwen LoRA gives the direction Gevers et al. 2014 report for all 8; the sign test is below 0.05 for Escherichia (26 papers up, 4 down), Faecalibacterium (2 up, 29 down) and Roseburia (0 up, 9 down), while Bacteroides (8 up, 10 down, p 0.82) is a coin flip. All three stay below 0.05 after correcting for the 30 genera tested (Benjamini-Hochberg q: Escherichia 0.0009, Faecalibacterium 0.00001, Roseburia 0.039); Coprococcus (0 up, 6 down, p 0.03), not a marker, does not. For BiomedBERT, Escherichia and Faecalibacterium pass the correction. BiomedBERT gives a direction for 7 and agrees on 6: it calls Bacteroides up (13 up, 5 down) and Blautia a tie. The hand labels give a direction for 5, and all 5 agree. Against the 16S data of crohns-microbiome-classifier (8 genera x 2 tissues): LoRA 15 of 16, BiomedBERT 13 of 14. Signs of the non-zero elastic-net coefficients match about as often as chance (LoRA 7 of 9 rectum, 7 of 11 ileum; BiomedBERT 5 of 10, 8 of 14), which is expected because each coefficient is adjusted for the other genera. The two models give the same label to 462 of 600 Crohn's rows. Counting by genus lumps species that go different ways (Bacteroides, Ruminococcus) |
