"""Step 3: split the labelled rows by paper and score two simple baselines.

  python scripts/split_and_baselines.py run                     # data/labels.csv -> data/split.csv, results/baselines.csv
  python scripts/split_and_baselines.py kappa data/relabel.csv  # agreement with your own first pass
  python scripts/split_and_baselines.py --selftest
"""
import csv, re, sys, tempfile, warnings
from collections import Counter
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold

from prepare_sentences import DATA, ROOT, check_rows

DIRECTIONS = ["increased", "decreased", "no_change", "no_relation"]  # "skip" rows are junk and are not scored


# Keyword rule written from the labelling guide, not tuned on the sentences.
SAME_RE = re.compile(r"\b(?:not|no|without)\b[^,;]{0,40}\b(?:differ\w*|chang\w*|alter\w*|increas\w*|decreas\w*|reduc\w*|deplet\w*"
                     r"|enrich\w*|higher|lower)|\b(?:unchanged|similar|comparable)\b", re.I)
WORD_RES = [("increased", re.compile(r"\b(?:increas\w*|enrich\w*|higher|elevat\w*|expan\w*|greater|overgrow\w*|more abundant)\b", re.I)),
            ("decreased", re.compile(r"\b(?:decreas\w*|reduc\w*|deplet\w*|lower\w*|diminish\w*|fewer|less abundant)\b", re.I))]
CLAUSE_RE = re.compile(r";|\b(?:whereas|while|but)\b", re.I)


def read_csv(path):
    with open(path, encoding="utf-8-sig", newline="") as f:  # Excel adds a BOM
        return list(csv.DictReader(f))


def ready_rows(rows):
    """Return the rows unchanged, or stop if labelling is unfinished or has typos."""
    problems = check_rows(rows) + [f"row {r['row_id']}: no label" for r in rows if not r["label"]]
    if problems:
        raise ValueError(f"{len(problems)} problems, fix these first:\n" + "\n".join(problems[:10]))
    return rows


def load_split(rows, path):
    """{pmid: 'train' or 'test'}. Drawn once and saved, so every model sits the same exam."""
    if path.exists():
        split = {r["pmid"]: r["split"] for r in read_csv(path)}
        new = {r["pmid"] for r in rows} - set(split)
        if new:
            raise ValueError(f"papers missing from {path}: {sorted(new)}. Give each one a split by hand.")
        return split
    pmids = [r["pmid"] for r in rows]
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=42).split(rows, [r["label"] for r in rows], pmids)
    test = {pmids[i] for _, (_, idx) in zip(range(3), folds) for i in idx}  # 3 of 10 folds = 30%
    split = {p: "test" if p in test else "train" for p in sorted(set(pmids))}
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("pmid", "split"), *split.items()])
    return split


def keyword_label(row):
    """Direction word nearest to the taxon, inside the taxon's part of the sentence."""
    clause = next((c for c in CLAUSE_RE.split(row["sentence"]) if row["taxon"] in c), row["sentence"])
    if SAME_RE.search(clause):
        return "no_change"
    start = clause.find(row["taxon"])
    end = start + len(row["taxon"])
    found = [(max(m.start() - end, start - m.end()), label) for label, rx in WORD_RES for m in rx.finditer(clause)]
    return min(found)[1] if found else "no_relation"


def macro_f1(gold, pred):
    """Mean F1 over the labels that occur in gold; a label with no test rows cannot be scored."""
    return float(f1_score(gold, pred, labels=[l for l in DIRECTIONS if l in gold], average="macro", zero_division=0))


def self_agreement(first, second):
    """(rows compared, Cohen's kappa) between your first labels and your relabelled rows."""
    old = {r["row_id"]: r["label"] for r in first}
    bad = [r["row_id"] for r in second if not r["label"] or not old.get(r["row_id"])]
    if bad:
        raise ValueError(f"rows without a label in both files: {bad[:10]}")
    return len(second), float(cohen_kappa_score([old[r["row_id"]] for r in second], [r["label"] for r in second]))


def cmd_run(labels=DATA / "labels.csv", split_path=DATA / "split.csv", out=ROOT / "results" / "baselines.csv"):
    rows = ready_rows(read_csv(labels))
    split = load_split(rows, split_path)
    parts = {s: [r for r in rows if split[r["pmid"]] == s and r["label"] != "skip"] for s in ("train", "test")}
    for s, rs in parts.items():
        print(f"{s}: {len(rs)} rows, {len({r['pmid'] for r in rs})} papers, {dict(Counter(r['label'] for r in rs))}")
    gold = [r["label"] for r in parts["test"]]
    missing = [l for l in DIRECTIONS if l not in gold]
    if missing:
        print(f"not in the test set, so not scored: {missing}")
    majority = Counter(r["label"] for r in parts["train"]).most_common(1)[0][0]
    results = [("majority class", macro_f1(gold, [majority] * len(gold))),
               ("keyword rule", macro_f1(gold, [keyword_label(r) for r in parts["test"]]))]
    out.parent.mkdir(exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("model", "test_macro_f1"), *results])
    for name, f1 in results:
        print(f"{name}: macro-F1 {f1:.3f}")


def fails(fn, *args):
    try:
        fn(*args)
    except ValueError:
        return True
    return False


def selftest():
    warnings.simplefilter("ignore")  # tiny made-up classes trigger sklearn's small-class warning
    tests = [test_ready, test_split, test_keyword, test_macro_f1, test_kappa]
    for t in tests:
        t()
    print("selftest ok")


def made_up_rows(n_papers=60):
    labels = DIRECTIONS + ["skip"]
    return [{"row_id": f"{p}-{i}", "pmid": str(p), "sentence": "Roseburia in CD", "taxon": "Roseburia", "disease": "CD",
             "label": labels[(p + i) % 5], "hedged": ""} for p in range(n_papers) for i in range(3)]


def test_ready():
    rows = made_up_rows()
    assert ready_rows(rows) == rows
    assert fails(ready_rows, rows + [dict(rows[0], label="")])  # unfinished labelling
    assert fails(ready_rows, rows + [dict(rows[0], label="down")])  # typo


def test_split():
    rows = made_up_rows()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "split.csv"
        split = load_split(rows, path)
        assert set(split) == {r["pmid"] for r in rows}  # every paper once, so never in both halves
        share = sum(split[r["pmid"]] == "test" for r in rows) / len(rows)
        assert 0.25 <= share <= 0.35, share
        for part in ("train", "test"):
            assert {r["label"] for r in rows if split[r["pmid"]] == part} == set(DIRECTIONS + ["skip"])
        # a saved split is never re-drawn, even if labels are corrected later
        assert load_split([dict(r, label="increased") for r in rows], path) == split
        assert fails(load_split, rows + [dict(rows[0], pmid="new")], path)


def test_keyword():
    def k(sentence, taxon):
        return keyword_label({"sentence": sentence, "taxon": taxon})
    two_sided = "Lower Faecalibacterium and Blautia, whereas higher Veillonella, were seen in CD."
    assert k(two_sided, "Blautia") == "decreased"
    assert k(two_sided, "Veillonella") == "increased"
    assert k("Escherichia was enriched in CD patients.", "Escherichia") == "increased"
    assert k("Bacteroides did not differ between IBD and controls.", "Bacteroides") == "no_change"
    assert k("Roseburia was not significantly reduced in UC.", "Roseburia") == "no_change"
    assert k("We profiled Akkermansia in UC biopsies.", "Akkermansia") == "no_relation"


def test_macro_f1():
    assert macro_f1(DIRECTIONS, DIRECTIONS) == 1
    # always "increased": F1 0.4 for that class, 0 for the other three
    assert abs(macro_f1(DIRECTIONS, ["increased"] * 4) - 0.1) < 1e-9
    # a label with no test rows cannot be scored, so it must not count as 0
    assert macro_f1(["increased", "decreased"], ["increased", "decreased"]) == 1


def test_kappa():
    first = [{"row_id": str(i), "label": l} for i, l in enumerate(["increased", "decreased", "skip", "no_change"])]
    assert self_agreement(first, first[:2]) == (2, 1.0)  # only relabelled rows count
    half = [dict(first[0]), dict(first[1], label="increased")]
    n, k = self_agreement(first, half)
    assert n == 2 and k < 1
    assert fails(self_agreement, first, [{"row_id": "99", "label": "skip"}])  # not in labels.csv
    assert fails(self_agreement, first, [dict(first[0], label="")])


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        if args == ["--selftest"]:
            selftest()
        elif args == ["run"]:
            cmd_run()
        elif args[:1] == ["kappa"] and len(args) == 2:
            n, k = self_agreement(read_csv(DATA / "labels.csv"), read_csv(args[1]))
            print(f"{n} relabelled rows, Cohen's kappa {k:.2f}")
        else:
            print(__doc__)
    except ValueError as e:
        sys.exit(f"STOP: {e}")
