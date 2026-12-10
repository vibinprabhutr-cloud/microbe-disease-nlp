"""Step 6: score every model on the same test papers.

  python scripts/evaluate.py run         # results/*_predictions.csv -> results/evaluation_*.csv, results/reliability.png
  python scripts/evaluate.py --selftest

Runs on your main Python (scikit-learn, numpy, matplotlib), not .venv: it reads saved predictions and loads no model.
  - macro-F1 with a 95% confidence interval from resampling whole test papers (rows of one paper are not independent)
  - paired differences between models on the same resamples
  - unsupported answers: a direction where the sentence states none, the wrong direction, a taxon not in the sentence, invalid output
  - calibration: ECE before and after temperature scaling fitted on the validation papers, and a reliability diagram
  - accuracy on negated and on hedged rows
"""
import csv, re, sys
from collections import Counter

import numpy as np
from sklearn.metrics import f1_score

from prepare_sentences import DATA, ROOT
from split_and_baselines import DIRECTIONS, keyword_label, load_split, read_csv, ready_rows

SEED, RESAMPLES, BINS = 42, 2000, 10
CLAIMS = DIRECTIONS[:3]  # increased, decreased, no_change: answers that state something about the taxon
PROB_FILES = {"BiomedBERT": "biomedbert", "Qwen zero-shot": "llm_zero", "Qwen few-shot": "llm_few", "Qwen LoRA": "llm_lora"}
COMPARE = [("Qwen LoRA", "BiomedBERT"), ("BiomedBERT", "keyword rule"), ("Qwen LoRA", "keyword rule"),
           ("Qwen few-shot", "Qwen zero-shot"), ("Qwen LoRA", "Qwen few-shot")]
NEGATION_RE = re.compile(r"\b(?:not|no|without|neither|nor|never|unchanged)\b|n't\b|\bfail(?:s|ed)? to\b", re.I)


def paper_resample(papers, rng):
    """Row indices of one bootstrap sample: test papers drawn with replacement, each drawn paper bringing all its rows."""
    by_paper = {}
    for i, p in enumerate(papers):
        by_paper.setdefault(p, []).append(i)
    keys = sorted(by_paper)
    return np.concatenate([by_paper[keys[k]] for k in rng.integers(len(keys), size=len(keys))])


def bootstrap(gold, preds, papers, labels, resamples=RESAMPLES, seed=SEED):
    """{model: macro-F1 on each resample}. All models share the same resamples, so differences are paired."""
    rng = np.random.default_rng(seed)
    gold, preds = np.array(gold), {m: np.array(p) for m, p in preds.items()}
    out = {m: np.empty(resamples) for m in preds}
    for b in range(resamples):
        take = paper_resample(papers, rng)
        for m, p in preds.items():
            out[m][b] = f1_score(gold[take], p[take], labels=labels, average="macro", zero_division=0)
    return out


def interval(values):
    return float(np.percentile(values, 2.5)), float(np.percentile(values, 97.5))


def unsupported(gold, pred, taxa_out=None, sentences=None):
    """Counts of answers that claim more than the sentence states. Missing a stated direction is an error, not a claim."""
    out = {"invented direction": (sum(g == "no_relation" and p in CLAIMS for g, p in zip(gold, pred)), gold.count("no_relation")),
           "wrong direction": (sum(g in CLAIMS and p in CLAIMS and p != g for g, p in zip(gold, pred)), sum(g in CLAIMS for g in gold)),
           "invalid output": (pred.count("invalid"), len(gold))}
    bad = [g == "no_relation" and p in CLAIMS or g in CLAIMS and p in CLAIMS and p != g or p == "invalid" for g, p in zip(gold, pred)]
    if taxa_out is not None:  # LLMs name the taxon they answered about
        away = [p != "invalid" and (not t.strip() or t.strip().lower() not in s.lower()) for t, s, p in zip(taxa_out, sentences, pred)]
        out["taxon not in sentence"] = (sum(away), len(gold))
        bad = [a or b for a, b in zip(bad, away)]
    out["any unsupported answer"] = (sum(bad), len(gold))
    return out


def softmax(z):
    e = np.exp(z - z.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def reliability(probs, gold_idx, bins=BINS):
    """(ECE, mean confidence per bin, share correct per bin, rows per bin) for the top-probability label."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == gold_idx
    which = np.minimum((conf * bins).astype(int), bins - 1)
    used = [b for b in range(bins) if (which == b).any()]
    c = np.array([conf[which == b].mean() for b in used])
    a = np.array([correct[which == b].mean() for b in used])
    n = np.array([(which == b).sum() for b in used])
    return float((np.abs(a - c) * n).sum() / len(conf)), c, a, n


def nll(logits, gold_idx, t=1.0):
    return float(-np.log(softmax(logits / t)[np.arange(len(gold_idx)), gold_idx] + 1e-12).mean())


def fit_temperature(logits, gold_idx):
    """The temperature (on a fine log grid) that minimises negative log-likelihood. It never changes which label wins."""
    grid = np.exp(np.linspace(np.log(0.05), np.log(20), 600))
    return float(grid[np.argmin([nll(logits, gold_idx, t) for t in grid])])


def plot_reliability(curves, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ink, ink2, gridline, axis = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    fig, axes = plt.subplots(1, len(curves), figsize=(3.1 * len(curves), 3.7), sharey=True, dpi=150)
    for ax, (name, c) in zip(axes, curves.items()):
        ax.plot([0, 1], [0, 1], color=axis, lw=1, ls=(0, (4, 3)), zorder=1)
        for key, color, marker, label in (("before", "#257de0", "o", "as trained"), ("after", "#f47230", "s", "after temperature scaling")):
            _, conf, acc, n = c[key]
            big = n >= 5  # a bin of 1-4 rows is noise; it still counts in ECE, weighted by its rows
            ax.plot(conf[big], acc[big], color=color, lw=2, marker=marker, ms=6, mec="white", mew=1, label=label, zorder=3)
        ax.set_title(f"{name}\nECE {c['before'][0]:.3f} → {c['after'][0]:.3f} (T = {c['T']:.2f})", color=ink, fontsize=9)
        ax.set(xlim=(0, 1.02), ylim=(0, 1.02), xticks=[0, .5, 1], yticks=[0, .5, 1])
        ax.grid(color=gridline, lw=0.6)
        ax.tick_params(colors=ink2, labelsize=8, length=0)
        for s in ax.spines.values():
            s.set_color(axis)
        ax.set_xlabel("confidence (top probability)", color=ink2, fontsize=8)
    axes[0].set_ylabel("share answered correctly", color=ink2, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, fontsize=8, labelcolor=ink2)
    fig.text(0.5, 0.005, "Dashed line: perfect calibration. Test papers; temperature fitted on the validation papers. Bins with under 5 rows not drawn.",
             ha="center", color=ink2, fontsize=7)
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path)
    plt.close(fig)


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def load(results):
    """Labelled rows by id, test row ids, {model: test predictions}, {model: prediction rows} for the models with probabilities."""
    rows = ready_rows(read_csv(DATA / "labels.csv"))
    split = load_split(rows, DATA / "split.csv")
    by_id = {r["row_id"]: r for r in rows}
    files = {m: read_csv(results / f"{f}_predictions.csv") for m, f in PROB_FILES.items()}
    test_ids = sorted(r["row_id"] for r in files["BiomedBERT"] if r["part"] == "test")
    for m, rs in files.items():
        if sorted(r["row_id"] for r in rs if r["part"] == "test") != test_ids:
            raise ValueError(f"{m} was scored on different test rows from BiomedBERT")
        if any(by_id[r["row_id"]]["label"] != r["gold"] for r in rs):
            raise ValueError(f"{m}'s saved gold labels differ from data/labels.csv: rerun it, or labels changed after it ran")
    if sorted(r["row_id"] for r in rows if split[r["pmid"]] == "test" and r["label"] != "skip") != test_ids:
        raise ValueError("the predictions' test rows are not the test papers in data/split.csv")
    majority = Counter(r["label"] for r in rows if split[r["pmid"]] == "train" and r["label"] != "skip").most_common(1)[0][0]
    preds = {"majority class": {i: majority for i in test_ids}, "keyword rule": {i: keyword_label(by_id[i]) for i in test_ids}}
    preds.update({m: {r["row_id"]: r["pred"] for r in rs if r["part"] == "test"} for m, rs in files.items()})
    return by_id, test_ids, preds, files


def scores(rows, part):
    """(logits, gold indices) for one part; LLM probabilities become log-probabilities so both kinds scale the same way."""
    rs = [r for r in rows if r["part"] == part]
    if "logit_increased" in rs[0]:
        z = np.array([[float(r[f"logit_{l}"]) for l in DIRECTIONS] for r in rs])
    else:
        z = np.log(np.clip(np.array([[float(r[f"prob_{l}"]) for l in DIRECTIONS] for r in rs]), 1e-12, None))
    return z, np.array([DIRECTIONS.index(r["gold"]) for r in rs])


def cmd_run(results=ROOT / "results"):
    by_id, ids, preds, files = load(results)
    gold = [by_id[i]["label"] for i in ids]
    papers = [by_id[i]["pmid"] for i in ids]
    labels = [l for l in DIRECTIONS if l in gold]
    pred_lists = {m: [p[i] for i in ids] for m, p in preds.items()}
    print(f"{len(ids)} test rows from {len(set(papers))} papers; macro-F1 over {labels}; {RESAMPLES} resamples of whole papers", flush=True)

    boot = bootstrap(gold, pred_lists, papers, labels)
    table, point = [], {}
    for m, p in pred_lists.items():
        f1 = point[m] = f1_score(gold, p, labels=labels, average="macro", zero_division=0)
        lo, hi = interval(boot[m])
        table.append((m, round(f1, 3), round(lo, 3), round(hi, 3), round(np.mean(np.array(p) == np.array(gold)), 3)))
        print(f"  {m:15s} macro-F1 {f1:.3f}  (95% CI {lo:.3f} to {hi:.3f})")
    write(results / "evaluation_scores.csv", ("model", "test_macro_f1", "ci_low", "ci_high", "accuracy"), table)

    print("paired differences (same resampled papers for both models):")
    diffs = []
    for a, b in COMPARE:
        d = boot[a] - boot[b]
        lo, hi = interval(d)
        diff = point[a] - point[b]
        diffs.append((f"{a} minus {b}", round(diff, 3), round(lo, 3), round(hi, 3), round(float((d <= 0).mean()), 3)))
        print(f"  {a} minus {b}: {diff:+.3f} (95% CI {lo:+.3f} to {hi:+.3f}); {a} not better in {(d <= 0).mean():.1%} of resamples")
    write(results / "evaluation_differences.csv", ("comparison", "difference", "ci_low", "ci_high", "share_of_resamples_not_better"), diffs)

    print("answers that claim more than the sentence states:")
    rows = []
    for m, p in pred_lists.items():
        llm = m.startswith("Qwen")
        test = {r["row_id"]: r for r in files[m] if r["part"] == "test"} if llm else None
        u = unsupported(gold, p, [test[i]["taxon_out"] for i in ids] if llm else None, [by_id[i]["sentence"] for i in ids] if llm else None)
        rows += [(m, kind, k, n, round(k / n, 3)) for kind, (k, n) in u.items()]
        print(f"  {m:15s} " + "; ".join(f"{kind} {k}/{n}" for kind, (k, n) in u.items()))
    write(results / "evaluation_unsupported.csv", ("model", "kind", "rows", "out_of", "rate"), rows)

    print("calibration (top-probability label; temperature fitted on the validation papers):")
    cal, curves = [], {}
    for m, rs in files.items():
        zv, gv = scores(rs, "val")
        zt, gt = scores(rs, "test")
        t = fit_temperature(zv, gv)
        before, after = reliability(softmax(zt), gt), reliability(softmax(zt / t), gt)
        curves[m] = {"before": before, "after": after, "T": t}
        agree = float(np.mean([DIRECTIONS[k] == r["pred"] for k, r in zip(zt.argmax(1), [r for r in rs if r["part"] == "test"])]))
        cal.append((m, round(t, 3), round(before[0], 3), round(after[0], 3), round(nll(zt, gt), 3), round(nll(zt, gt, t), 3), round(agree, 3)))
        print(f"  {m:15s} T {t:.2f}: ECE {before[0]:.3f} -> {after[0]:.3f}; NLL {nll(zt, gt):.3f} -> {nll(zt, gt, t):.3f}; "
              f"top-probability label = answer given in {agree:.0%} of rows")
    write(results / "evaluation_calibration.csv",
          ("model", "temperature", "ece_before", "ece_after", "nll_before", "nll_after", "top_prob_label_equals_answer"), cal)
    plot_reliability(curves, results / "reliability.png")

    print("accuracy on negated and hedged rows (too few rows for a reliable macro-F1):")
    subsets = {"negated": [bool(NEGATION_RE.search(by_id[i]["sentence"])) for i in ids],
               "hedged": [by_id[i]["hedged"].strip().lower() == "yes" for i in ids]}
    sub = []
    for name, mask in subsets.items():
        for inside in (True, False):
            keep = [k for k, x in enumerate(mask) if x == inside]
            label = name if inside else f"not {name}"
            for m, p in pred_lists.items():
                sub.append((m, label, len(keep), round(float(np.mean([p[k] == gold[k] for k in keep])), 3)))
            print(f"  {label} ({len(keep)} rows): " + ", ".join(f"{m} {a:.2f}" for m, lab, n, a in sub[-len(pred_lists):]))
    write(results / "evaluation_subsets.csv", ("model", "subset", "rows", "accuracy"), sub)
    print("wrote results/evaluation_*.csv and results/reliability.png")


def selftest():
    for t in (test_paper_resample, test_bootstrap, test_unsupported, test_reliability, test_temperature, test_negation):
        t()
    print("selftest ok")


def test_paper_resample():
    papers = ["a", "a", "a", "b", "c", "c"]
    take = paper_resample(papers, np.random.default_rng(0))
    drawn = Counter(papers[i] for i in take)
    sizes = Counter(papers)
    assert all(drawn[p] % sizes[p] == 0 for p in drawn)  # whole papers only
    assert sum(drawn[p] // sizes[p] for p in drawn) == 3  # as many papers as there are


def test_bootstrap():
    gold = ["increased", "decreased", "no_relation"] * 20
    papers = [str(i // 3) for i in range(60)]
    noisy = [g if i % 4 else "no_relation" for i, g in enumerate(gold)]
    labels = ["increased", "decreased", "no_relation"]
    b = bootstrap(gold, {"perfect": gold, "noisy": noisy, "same": noisy}, papers, labels, resamples=300)
    assert (b["perfect"] == 1).all()
    assert (b["noisy"] == b["same"]).all()  # paired: the same resamples for every model
    lo, hi = interval(b["noisy"])
    assert lo < f1_score(gold, noisy, labels=labels, average="macro") < hi


def test_unsupported():
    gold = ["no_relation", "increased", "increased", "decreased", "no_relation"]
    pred = ["increased", "decreased", "no_relation", "decreased", "invalid"]
    u = unsupported(gold, pred)
    assert u["invented direction"] == (1, 2)  # row 1
    assert u["wrong direction"] == (1, 3)  # row 2; row 3 missed a direction, which is not a claim
    assert u["invalid output"] == (1, 5)
    assert u["any unsupported answer"] == (3, 5)
    sent = ["Roseburia in CD", "Roseburia in CD", "Roseburia in CD", "Roseburia in CD", "Roseburia in CD"]
    u = unsupported(gold, pred, ["roseburia", "Blautia", "", "Roseburia ", ""], sent)
    assert u["taxon not in sentence"] == (2, 5)  # Blautia, and an empty taxon; the invalid row is counted once, as invalid
    assert u["any unsupported answer"] == (4, 5)


def test_reliability():
    gold = np.array([0] * 7 + [1] * 3)
    probs = np.tile([0.7, 0.1, 0.1, 0.1], (10, 1))  # 70% sure and right 7 times in 10
    ece, conf, acc, n = reliability(probs, gold)
    assert abs(ece) < 1e-9 and list(n) == [10] and abs(acc[0] - 0.7) < 1e-9
    always_sure = np.tile([0.99, 0.0033, 0.0033, 0.0034], (10, 1))
    assert abs(reliability(always_sure, gold)[0] - 0.29) < 1e-6
    assert reliability(np.tile([1.0, 0, 0, 0], (2, 1)), np.array([0, 0]))[3].tolist() == [2]  # confidence 1.0 lands in the top bin


def test_temperature():
    rng = np.random.default_rng(1)
    gold = rng.integers(4, size=400)
    right = rng.random(400) < 0.6
    top = np.where(right, gold, (gold + 1) % 4)
    logits = np.full((400, 4), 0.0)
    logits[np.arange(400), top] = 8.0  # 60% right but about 99.9% sure: overconfident
    t = fit_temperature(logits, gold)
    assert t > 1
    assert nll(logits, gold, t) < nll(logits, gold)
    assert reliability(softmax(logits / t), gold)[0] < reliability(softmax(logits), gold)[0]
    assert (softmax(logits / t).argmax(1) == softmax(logits).argmax(1)).all()  # scaling never changes the answer


def test_negation():
    yes = ["Bacteroides did not differ in CD.", "Roseburia was not reduced.", "No significant difference in UC.",
           "Abundance was unchanged in UC.", "It wasn't altered.", "Blautia failed to differ."]
    no = ["Roseburia was depleted in CD.", "Compared with non-IBD controls, Escherichia rose.", "Notably, Blautia fell."]
    assert all(NEGATION_RE.search(s) for s in yes)
    assert not any(NEGATION_RE.search(s) for s in no)


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        if args == ["--selftest"]:
            selftest()
        elif args == ["run"]:
            cmd_run()
        else:
            print(__doc__)
    except ValueError as e:
        sys.exit(f"STOP: {e}")
