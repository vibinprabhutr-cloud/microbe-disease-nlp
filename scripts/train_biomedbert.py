"""Step 4: fine-tune BiomedBERT on your labels, with a plain PyTorch training loop.

  .venv/Scripts/python scripts/train_biomedbert.py run 43      # one training run with seed 43 (default 42); needs data/split.csv
  .venv/Scripts/python scripts/train_biomedbert.py pick        # choose the run with the best validation score
  .venv/Scripts/python scripts/train_biomedbert.py all         # step 7: the chosen model reads data/candidates_all.csv
  .venv/Scripts/python scripts/train_biomedbert.py --selftest  # tiny made-up model, no download

Each run writes results/biomedbert_seeds/seed<N>.csv and seed<N>_predictions.csv and models/biomedbert_seed<N>/.
`pick` copies the chosen run's predictions (logits for the validation and test rows, used in step 6) to
results/biomedbert_predictions.csv and writes results/biomedbert.csv with the spread of test scores over all runs.
"""
import csv, random, re, sys, tempfile, warnings
from pathlib import Path

import torch
from sklearn.model_selection import StratifiedGroupKFold
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BertConfig,
                          BertForSequenceClassification, BertTokenizerFast, get_linear_schedule_with_warmup)

from prepare_sentences import DATA, ROOT
from split_and_baselines import DIRECTIONS, load_split, macro_f1, made_up_rows, read_csv, ready_rows

MODEL = "microsoft/BiomedNLP-BiomedBERT-base-uncased-abstract-fulltext"  # MIT licence
MARKERS = ["[TAX]", "[/TAX]", "[DIS]", "[/DIS]"]
SEED = 42


def find(sentence, text):
    """(start, end) of text in sentence: a whole-word match if there is one, else the plain text."""
    m = re.search(rf"(?<!\w){re.escape(text)}(?!\w)", sentence)
    if m:
        return m.span()
    i = sentence.find(text)
    if i < 0:
        raise ValueError(f"'{text}' is not in the sentence: {sentence[:80]}")
    return i, i + len(text)


def mark(row):
    """The sentence with [TAX] ... [/TAX] around the row's taxon and [DIS] ... [/DIS] around its disease."""
    s = row["sentence"]
    spans = sorted([(*find(s, row["taxon"]), *MARKERS[:2]), (*find(s, row["disease"]), *MARKERS[2:])], reverse=True)
    for i, j, open_, close in spans:  # right to left, so earlier positions stay valid
        s = f"{s[:i]}{open_} {s[i:j]} {close}{s[j:]}"
    return s


def val_papers(rows):
    """About 1/6 of the training papers, held out to pick the best epoch (early stopping)."""
    pmids = [r["pmid"] for r in rows]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # no_change has fewer rows than folds
        _, idx = next(StratifiedGroupKFold(n_splits=6, shuffle=True, random_state=SEED)
                      .split(rows, [r["label"] for r in rows], pmids))
    return {pmids[i] for i in idx}


def add_markers(tokenizer, model):
    tokenizer.add_special_tokens({"additional_special_tokens": MARKERS})  # one token each, never lower-cased or split
    model.resize_token_embeddings(len(tokenizer))


def encode(tokenizer, rows):
    enc = tokenizer([mark(r) for r in rows], truncation=True, max_length=512)
    if max(map(len, enc["input_ids"])) >= 512:
        raise ValueError("a sentence is too long for BERT (512 tokens)")
    return [{k: enc[k][i] for k in enc} for i in range(len(rows))]


def logits_for(model, tokenizer, items, size=32):
    model.eval()
    with torch.no_grad():
        return torch.cat([model(**tokenizer.pad(items[i:i + size], return_tensors="pt")).logits
                          for i in range(0, len(items), size)])


def train(model, tokenizer, train_rows, val_rows, lr=2e-5, batch=16, max_epochs=10, patience=2, seed=SEED):
    """Fine-tune with AdamW and linear warm-up; stop when validation macro-F1 has not improved for `patience`
    epochs, then restore the best epoch's weights. Returns validation macro-F1 per epoch."""
    torch.manual_seed(seed)
    random.seed(seed)
    X = encode(tokenizer, train_rows)
    y = torch.tensor([DIRECTIONS.index(r["label"]) for r in train_rows])
    V, gold = encode(tokenizer, val_rows), [r["label"] for r in val_rows]
    steps = max_epochs * -(-len(X) // batch)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    order = torch.Generator().manual_seed(seed)
    history, best_state = [], None
    for epoch in range(max_epochs):
        model.train()
        for idx in torch.randperm(len(X), generator=order).split(batch):
            loss = model(**tokenizer.pad([X[i] for i in idx.tolist()], return_tensors="pt"), labels=y[idx]).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        f1 = macro_f1(gold, [DIRECTIONS[i] for i in logits_for(model, tokenizer, V).argmax(1).tolist()])
        print(f"epoch {epoch + 1}: validation macro-F1 {f1:.3f}", flush=True)
        if not history or f1 > max(history):
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        history.append(f1)
        if len(history) - 1 - history.index(max(history)) >= patience:
            break
    model.load_state_dict(best_state)
    return history


def parts():
    """(fit, val, test) rows: step 3's split, with 1/6 of the training papers held out for choosing the epoch."""
    if not (DATA / "split.csv").exists():
        raise ValueError("data/split.csv is missing: run step 3 first")
    rows = [r for r in ready_rows(read_csv(DATA / "labels.csv")) if r["label"] != "skip"]
    split = load_split(rows, DATA / "split.csv")
    train_all = [r for r in rows if split[r["pmid"]] == "train"]
    # saved once, like split.csv: StratifiedGroupKFold picks different papers in other scikit-learn versions (Kaggle)
    path = DATA / "val_papers.txt"
    if path.exists():
        held = set(path.read_text().split())
        if not held <= {r["pmid"] for r in train_all}:
            raise ValueError(f"{path.name} names papers that are not training papers in split.csv")
    else:
        held = val_papers(train_all)
        path.write_text("\n".join(sorted(held)) + "\n")
    fit = [r for r in train_all if r["pmid"] not in held]
    val = [r for r in train_all if r["pmid"] in held]
    test = [r for r in rows if split[r["pmid"]] == "test"]
    print(f"fit {len(fit)} rows, validation {len(val)} rows ({len(held)} papers), test {len(test)} rows", flush=True)
    return fit, val, test


def cmd_run(seed=SEED, out=ROOT / "results" / "biomedbert_seeds", models=ROOT / "models"):
    """Train with one seed (the seed sets the classifier's starting weights, dropout and the order of training rows)."""
    fit, val, test = parts()
    torch.manual_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        MODEL, num_labels=len(DIRECTIONS), id2label=dict(enumerate(DIRECTIONS)), label2id={l: i for i, l in enumerate(DIRECTIONS)})
    add_markers(tokenizer, model)
    history = train(model, tokenizer, fit, val, seed=seed)
    preds = []
    for part, rs in (("val", val), ("test", test)):
        for r, lg in zip(rs, logits_for(model, tokenizer, encode(tokenizer, rs)).tolist()):
            preds.append({"row_id": r["row_id"], "pmid": r["pmid"], "part": part, "gold": r["label"],
                          "pred": DIRECTIONS[lg.index(max(lg))], **{f"logit_{d}": round(x, 6) for d, x in zip(DIRECTIONS, lg)}})
    test_f1 = macro_f1(*zip(*[(p["gold"], p["pred"]) for p in preds if p["part"] == "test"]))
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"seed{seed}_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(preds[0]))
        w.writeheader()
        w.writerows(preds)
    best = history.index(max(history)) + 1
    with open(out / f"seed{seed}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("model", "seed", "epochs_run", "best_epoch", "val_macro_f1", "test_macro_f1"),
                                 ("BiomedBERT", seed, len(history), best, round(max(history), 4), round(test_f1, 4))])
    model.save_pretrained(models / f"biomedbert_seed{seed}")
    tokenizer.save_pretrained(models / f"biomedbert_seed{seed}")
    print(f"seed {seed}: best epoch {best}; validation macro-F1 {max(history):.3f}; test macro-F1 {test_f1:.3f}")


def choose_seed(runs):
    """The run with the best validation macro-F1 (lowest seed on a tie), and the spread of test macro-F1 over all runs.
    Test scores never decide which run is used."""
    best = max(runs, key=lambda r: (float(r["val_macro_f1"]), -int(r["seed"])))
    tests = [float(r["test_macro_f1"]) for r in runs]
    mean = sum(tests) / len(tests)
    sd = (sum((x - mean) ** 2 for x in tests) / (len(tests) - 1)) ** 0.5 if len(tests) > 1 else 0.0
    return best, {"runs": len(runs), "test_mean": mean, "test_sd": sd, "test_min": min(tests), "test_max": max(tests)}


def cmd_pick(seeds=ROOT / "results" / "biomedbert_seeds", out=ROOT / "results"):
    runs = [read_csv(f)[0] for f in sorted(seeds.glob("seed*.csv")) if not f.stem.endswith("_predictions")]
    if not runs:
        raise ValueError(f"no runs in {seeds}: run `run <seed>` first")
    best, s = choose_seed(runs)
    (out / "biomedbert_predictions.csv").write_bytes((seeds / f"seed{best['seed']}_predictions.csv").read_bytes())
    with open(out / "biomedbert.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("model", "runs", "seeds", "chosen_seed", "chosen_best_epoch", "chosen_val_macro_f1", "chosen_test_macro_f1",
                                  "test_mean", "test_sd", "test_min", "test_max"),
                                 ("BiomedBERT", s["runs"], " ".join(r["seed"] for r in runs), best["seed"], best["best_epoch"],
                                  best["val_macro_f1"], best["test_macro_f1"], *(round(s[k], 4) for k in ("test_mean", "test_sd", "test_min", "test_max")))])
    for r in runs:
        print(f"seed {r['seed']}: best epoch {r['best_epoch']}, validation {float(r['val_macro_f1']):.3f}, test {float(r['test_macro_f1']):.3f}")
    print(f"chosen by validation: seed {best['seed']} (test {float(best['test_macro_f1']):.3f}). Test over {s['runs']} runs: "
          f"mean {s['test_mean']:.3f}, SD {s['test_sd']:.3f}, range {s['test_min']:.3f}-{s['test_max']:.3f}. "
          f"results/biomedbert_predictions.csv is now seed {best['seed']}'s.")


def cmd_all(out=ROOT / "results", models=ROOT / "models"):
    """Step 7: the chosen run's model reads every candidate row, labelled or not."""
    if not (out / "biomedbert.csv").exists() or "chosen_seed" not in read_csv(out / "biomedbert.csv")[0]:
        raise ValueError("results/biomedbert.csv has no chosen seed: run `pick` first")
    model_dir = models / f"biomedbert_seed{read_csv(out / 'biomedbert.csv')[0]['chosen_seed']}"
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    rows = read_csv(DATA / "candidates_all.csv")
    lgs = logits_for(model, tokenizer, encode(tokenizer, rows)).tolist()
    with open(out / "biomedbert_all_predictions.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["row_id", "pmid", "pred", *(f"logit_{d}" for d in DIRECTIONS)])
        w.writerows([r["row_id"], r["pmid"], DIRECTIONS[lg.index(max(lg))], *(round(x, 6) for x in lg)] for r, lg in zip(rows, lgs))
    print(f"{model_dir.name} read {len(rows)} rows: results/biomedbert_all_predictions.csv")


def tiny_model(d):
    words = "[PAD] [UNK] [CLS] [SEP] [MASK] roseburia dorea was lower higher in cd uc .".split()
    vocab = Path(d) / "vocab.txt"
    vocab.write_text("\n".join(words), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(vocab))
    torch.manual_seed(SEED)
    model = BertForSequenceClassification(BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
                                                     intermediate_size=64, num_labels=4, hidden_dropout_prob=0.0,
                                                     attention_probs_dropout_prob=0.0))  # smaller sizes cannot learn the toy task
    add_markers(tokenizer, model)
    return model, tokenizer


def row(i, sentence, label, taxon="Roseburia", disease="CD"):
    return {"row_id": str(i), "pmid": str(i), "sentence": sentence, "taxon": taxon, "disease": disease, "label": label}


def test_mark():
    assert mark(row(1, "Roseburia was lower in CD.", "")) == "[TAX] Roseburia [/TAX] was lower in [DIS] CD [/DIS]."
    assert mark(row(1, "In CD, Dorea rose.", "", taxon="Dorea")) == "In [DIS] CD [/DIS], [TAX] Dorea [/TAX] rose."
    # the bare genus, not the longer name that starts with it
    assert mark(row(1, "Bacteroides_bacterium_M7 and Bacteroides rose in UC", "", taxon="Bacteroides", disease="UC")) == \
        "Bacteroides_bacterium_M7 and [TAX] Bacteroides [/TAX] rose in [DIS] UC [/DIS]"
    # no whole-word match (e.g. "L. paracaseiL21" in candidates_all.csv): fall back to the plain text
    assert mark(row(1, "RoseburiaL21 rose in CD", "")) == "[TAX] Roseburia [/TAX]L21 rose in [DIS] CD [/DIS]"
    try:
        mark(row(1, "Dorea rose in CD", ""))
        raise AssertionError("a taxon missing from the sentence must be refused")
    except ValueError:
        pass


def test_val_papers():
    rows = made_up_rows(120)
    val = val_papers(rows)
    papers = {r["pmid"] for r in rows}
    assert val < papers and 0.1 <= len(val) / len(papers) <= 0.25, len(val)


def test_markers_stay_whole():
    with tempfile.TemporaryDirectory() as d:
        model, tokenizer = tiny_model(d)
        tokens = tokenizer.convert_ids_to_tokens(encode(tokenizer, [row(1, "Roseburia was lower in CD.", "")])[0]["input_ids"])
        assert tokens == ["[CLS]", "[TAX]", "roseburia", "[/TAX]", "was", "lower", "in", "[DIS]", "cd", "[/DIS]", ".", "[SEP]"], tokens


def test_train_learns_and_keeps_best():
    data = [row(i, f"Roseburia was {('lower', 'higher')[i % 2]} in CD.", ("decreased", "increased")[i % 2]) for i in range(48)]
    with tempfile.TemporaryDirectory() as d:
        model, tokenizer = tiny_model(d)
        history = train(model, tokenizer, data[:40], data[40:], lr=3e-3, batch=8, max_epochs=15, patience=15)
        assert max(history) == 1.0, history
        preds = [DIRECTIONS[i] for i in logits_for(model, tokenizer, encode(tokenizer, data[40:])).argmax(1)]
        assert macro_f1([r["label"] for r in data[40:]], preds) == max(history)  # best epoch's weights restored


def test_early_stopping():
    data = [row(i, "Roseburia was lower in CD.", "decreased") for i in range(8)]
    with tempfile.TemporaryDirectory() as d:
        model, tokenizer = tiny_model(d)
        assert len(train(model, tokenizer, data, data, lr=0.0, batch=4, max_epochs=10, patience=2)) == 3  # 1 + patience


def test_choose_seed():
    runs = [{"seed": "42", "best_epoch": "3", "val_macro_f1": "0.45", "test_macro_f1": "0.57"},
            {"seed": "43", "best_epoch": "6", "val_macro_f1": "0.44", "test_macro_f1": "0.67"},
            {"seed": "44", "best_epoch": "5", "val_macro_f1": "0.45", "test_macro_f1": "0.62"}]
    best, s = choose_seed(runs)
    assert best["seed"] == "42"  # best validation, lower seed on a tie; the best test score (43) plays no part
    assert s["runs"] == 3 and abs(s["test_mean"] - 0.62) < 1e-9 and abs(s["test_sd"] - 0.05) < 1e-9
    assert (s["test_min"], s["test_max"]) == (0.57, 0.67)


def test_saved_model_reloads():
    """`all` reloads a saved run; the markers must still be single tokens and the answers the same."""
    with tempfile.TemporaryDirectory() as d:
        model, tokenizer = tiny_model(d)
        items = encode(tokenizer, [row(1, "Roseburia was lower in CD.", ""), row(2, "Dorea higher in UC", "", "Dorea", "UC")])
        model.save_pretrained(Path(d) / "saved")
        tokenizer.save_pretrained(Path(d) / "saved")
        tok2 = AutoTokenizer.from_pretrained(Path(d) / "saved")
        again = AutoModelForSequenceClassification.from_pretrained(Path(d) / "saved")
        items2 = encode(tok2, [row(1, "Roseburia was lower in CD.", ""), row(2, "Dorea higher in UC", "", "Dorea", "UC")])
        assert [i["input_ids"] for i in items] == [i["input_ids"] for i in items2]
        assert torch.allclose(logits_for(model, tokenizer, items), logits_for(again, tok2, items2), atol=1e-5)


def selftest():
    for t in (test_mark, test_val_papers, test_markers_stay_whole, test_train_learns_and_keeps_best, test_early_stopping,
              test_choose_seed, test_saved_model_reloads):
        t()
    print("selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        if args == ["--selftest"]:
            selftest()
        elif args[:1] == ["run"] and len(args) <= 2:
            cmd_run(int(args[1]) if len(args) == 2 else SEED)
        elif args == ["pick"]:
            cmd_pick()
        elif args == ["all"]:
            cmd_all()
        else:
            print(__doc__)
    except ValueError as e:
        sys.exit(f"STOP: {e}")
