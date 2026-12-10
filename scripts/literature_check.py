"""Step 7: what the abstracts say about each genus in Crohn's disease, read by the models, compared with crohns_classifier.

  python scripts/literature_check.py run
  python scripts/literature_check.py --selftest

Runs on your main Python (needs scipy). Reads every model output that exists:
  results/biomedbert_all_predictions.csv   (.venv/Scripts/python scripts/train_biomedbert.py all)
  results/llm_lora_all_predictions.csv     (python scripts/llm_classify.py lora_all, on Kaggle)
and your own labels for the rows you labelled, as a reference. Writes
  results/literature_cd_genera.csv          per source and genus: papers saying up / down, the overall direction, a sign test
  results/literature_vs_markers.csv         the 8 marker genera: Gevers et al. 2014, your 16S data, and each source
  results/literature_vs_coefficients.csv    genera with a non-zero elastic-net coefficient, by tissue, against each source
"""
import csv, json, re, sys
from collections import Counter, defaultdict

from scipy.stats import binomtest, false_discovery_control

from prepare_sentences import DATA, ROOT
from split_and_baselines import read_csv

CROHNS = ROOT.parent / "crohns_classifier" / "results"
SOURCES = {"BiomedBERT": "biomedbert_all_predictions.csv", "Qwen LoRA": "llm_lora_all_predictions.csv"}
CD_RE = re.compile(r"crohn|^cd$", re.I)
ABBREV_RE = re.compile(r"^([A-Z])\.\s*([a-z]+)")


def is_cd(disease):
    return bool(CD_RE.search(disease.strip()))


def spelled_out(texts):
    """{(initial, epithet): genus} from every 'Genus epithet' written in full in the texts; the most common genus wins."""
    seen = defaultdict(Counter)
    for t in texts:
        for g, e in re.findall(r"\b([A-Z][a-z]{2,})\s+([a-z]{3,})\b", t):
            seen[(g[0], e)][g] += 1
    return {k: c.most_common(1)[0][0] for k, c in seen.items()}


def genus_of(taxon, abstract, corpus):
    """The genus of a taxon mention: its first word, or for 'F. prausnitzii' the genus spelled out in the same abstract
    (else anywhere in the abstracts). None if it cannot be resolved."""
    taxon = taxon.strip()
    m = ABBREV_RE.match(taxon)
    if m:
        local = re.search(rf"\b({m[1]}[a-z]{{2,}})\s+{m[2]}\b", abstract)
        return local[1] if local else corpus.get((m[1], m[2]))
    w = re.match(r"[A-Z][a-z]+\b", taxon)
    return w[0] if w else None


def paper_calls(rows):
    """{(genus, pmid): 'up' | 'down' | 'mixed' | 'no_change'}: each paper counts once per genus, however many sentences it has."""
    by = defaultdict(Counter)
    for r in rows:
        by[(r["genus"], r["pmid"])][r["label"]] += 1
    calls = {}
    for k, c in by.items():
        if c["increased"] or c["decreased"]:
            calls[k] = "up" if c["increased"] > c["decreased"] else "down" if c["decreased"] > c["increased"] else "mixed"
        elif c["no_change"]:
            calls[k] = "no_change"
    return calls


def genus_table(rows):
    """One summary per genus. direction is up or down when more papers say so, 'tie' when as many say each, 'none' without any.
    bh_q is the sign-test p corrected for testing every genus at once (Benjamini-Hochberg false-discovery rate)."""
    calls = paper_calls(rows)
    out, p = {}, {}
    for g, n in sorted(Counter(r["genus"] for r in rows).items()):
        c = Counter(v for (gg, _), v in calls.items() if gg == g)
        up, down = c["up"], c["down"]
        out[g] = {"rows": n, "papers": len({r["pmid"] for r in rows if r["genus"] == g}), "papers_up": up, "papers_down": down,
                  "papers_mixed": c["mixed"], "papers_no_change": c["no_change"],
                  "direction": "up" if up > down else "down" if down > up else "tie" if up else "none", "sign_test_p": "", "bh_q": ""}
        if up + down:
            p[g] = binomtest(up, up + down).pvalue
    for g, pv, q in zip(p, p.values(), false_discovery_control(list(p.values())) if p else []):
        out[g].update(sign_test_p=float(f"{pv:.3g}"), bh_q=float(f"{q:.3g}"))  # 3 significant figures, so tiny p is not shown as 0.0
    return out


def agreement(pairs):
    """(agree, compared) over (literature direction, reference direction) pairs where the literature says up or down."""
    used = [(a, b) for a, b in pairs if a in ("up", "down")]
    return sum(a == b for a, b in used), len(used)


def short(t, g):
    s = t.get(g)
    return f"{s['direction']} ({s['papers_up']} up, {s['papers_down']} down)" if s else "not mentioned"


def write(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header, *rows])


def cd_rows(results):
    """{source: rows with genus, pmid, label} for Crohn's disease rows whose genus is one the Crohn's model could use."""
    cands = {r["row_id"]: r for r in read_csv(DATA / "candidates_all.csv")}
    with open(DATA / "abstracts.jsonl", encoding="utf-8") as f:
        papers = {p["pmid"]: f"{p.get('title', '')} {p.get('abstract', '')}" for p in map(json.loads, f)}
    corpus = spelled_out(papers.values())
    sources = {"your labels": {r["row_id"]: r["label"] for r in read_csv(DATA / "labels.csv") if r["label"] != "skip"}}
    for name, f in SOURCES.items():
        if (results / f).exists():
            preds = {r["row_id"]: r["pred"] for r in read_csv(results / f)}
            if set(preds) != set(cands):
                raise ValueError(f"{f} does not cover exactly the rows of data/candidates_all.csv: rerun it")
            sources[name] = preds
        else:
            print(f"{f} not found: {name} left out")
    genus = {i: genus_of(r["taxon"], papers.get(r["pmid"], ""), corpus) for i, r in cands.items() if is_cd(r["disease"])}
    return {s: [{"row_id": i, "genus": genus[i], "pmid": cands[i]["pmid"], "label": lab} for i, lab in p.items() if i in genus and genus[i]]
            for s, p in sources.items()}, genus


def cmd_run(results=ROOT / "results"):
    markers = read_csv(CROHNS / "marker_check.csv")
    coefs = {site: [(n[3:], float(c)) for n, c in list(csv.reader(open(CROHNS / f"coefficients_{site}.csv")))[1:] if n.startswith("g__")]
             for site in ("rectum", "ileum")}
    targets = {m["genus"][3:] for m in markers} | {g for site in coefs.values() for g, _ in site}
    rows, genus = cd_rows(results)
    resolved = sum(g is not None for g in genus.values())
    print(f"{len(genus)} Crohn's disease rows; genus found for {resolved}; {sum(g in targets for g in genus.values())} are one of the "
          f"{len(targets)} genera in the Crohn's 16S tables")
    tables = {s: genus_table([r for r in rs if r["genus"] in targets]) for s, rs in rows.items()}
    write(results / "literature_cd_genera.csv", ("source", "genus", "rows", "papers", "papers_up", "papers_down", "papers_mixed",
                                                 "papers_no_change", "direction", "sign_test_p", "bh_q"),
          [(s, g, *v.values()) for s, t in tables.items() for g, v in t.items()])

    for s, t in tables.items():
        sig = [f"{g} {v['direction']} (q {v['bh_q']})" for g, v in t.items() if v["bh_q"] != "" and v["bh_q"] < 0.05]
        print(f"{s}: q < 0.05 after correcting for the {sum(v['bh_q'] != '' for v in t.values())} genera tested: {', '.join(sig) or 'none'}")
    sources = list(tables)
    print("\nThe 8 marker genera (reported: Gevers et al. 2014; observed: your 16S data, rectum / ileum):")
    genera = list(dict.fromkeys(m["genus"][3:] for m in markers))
    rep = {m["genus"][3:]: m["reported_in_CD"] for m in markers}
    obs = {(m["site"], m["genus"][3:]): m["observed"] for m in markers}
    out = []
    for g in genera:
        out.append((g, rep[g], obs[("rectum", g)], obs[("ileum", g)], *(short(tables[s], g) for s in sources)))
        print(f"  {g:16s} reported {rep[g]:4s} observed {obs[('rectum', g)]}/{obs[('ileum', g)]:4s} | " +
              " | ".join(f"{s}: {short(tables[s], g)}" for s in sources))
    write(results / "literature_vs_markers.csv", ("genus", "reported_in_CD", "observed_rectum", "observed_ileum", *sources), out)
    for s in sources:
        d = {g: tables[s].get(g, {}).get("direction", "not mentioned") for g in genera}
        a, n = agreement((d[g], rep[g]) for g in genera)
        o, m = agreement((d[g], obs[(site, g)]) for g in genera for site in ("rectum", "ileum"))
        print(f"  {s}: agrees with the reported direction for {a} of the {n} marker genera it gives a direction for "
              f"(of 8); with your 16S data in {o} of {m} genus-tissue checks (of 16)")

    print("\nGenera with a non-zero elastic-net coefficient (positive = more in CD):")
    out = []
    for site, cs in coefs.items():
        nz = [(g, c) for g, c in cs if c != 0]
        for g, c in nz:
            out.append((site, g, round(c, 4), *(short(tables[s], g) for s in sources)))
        for s in sources:
            a, n = agreement((tables[s].get(g, {}).get("direction", "not mentioned"), "up" if c > 0 else "down") for g, c in nz)
            print(f"  {site}: {s} gives a direction for {n} of {len(nz)} genera and matches the coefficient's sign for {a}")
    write(results / "literature_vs_coefficients.csv", ("site", "genus", "coefficient", *sources), out)

    if {"BiomedBERT", "Qwen LoRA"} <= set(rows):
        b = {r["row_id"]: r["label"] for r in rows["BiomedBERT"]}
        q = {r["row_id"]: r["label"] for r in rows["Qwen LoRA"]}
        same = sum(b[k] == q[k] for k in b)
        a, n = agreement((tables["BiomedBERT"].get(g, {}).get("direction"), tables["Qwen LoRA"].get(g, {}).get("direction"))
                         for g in targets)
        print(f"\nBiomedBERT and Qwen LoRA give the same label to {same} of {len(b)} Crohn's rows; "
              f"of {n} genera BiomedBERT gives a direction for, LoRA gives the same direction for {a}")
    print("wrote results/literature_cd_genera.csv, literature_vs_markers.csv, literature_vs_coefficients.csv")


def selftest():
    for t in (test_is_cd, test_genus_of, test_paper_calls, test_genus_table, test_bh_q, test_agreement):
        t()
    print("selftest ok")


def test_is_cd():
    assert all(map(is_cd, ["CD", "Crohn's disease", "Crohn's Disease", "Crohn's"]))
    assert not any(map(is_cd, ["UC", "IBD", "ulcerative colitis", "CDI", "colorectal cancer"]))


def test_genus_of():
    corpus = spelled_out(["Escherichia coli was higher.", "Faecalibacterium prausnitzii fell; Faecalibacterium prausnitzii again."])
    assert genus_of("Faecalibacterium prausnitzii", "", corpus) == "Faecalibacterium"
    assert genus_of("Roseburia", "", corpus) == "Roseburia"
    assert genus_of("F. prausnitzii", "Fusobacterium prausnitzii in this abstract", corpus) == "Fusobacterium"  # the abstract wins
    assert genus_of("F. prausnitzii", "only the short form here", corpus) == "Faecalibacterium"  # else the other abstracts
    assert genus_of("E.coli", "", corpus) == "Escherichia"
    assert genus_of("C. leptum", "", corpus) is None  # never spelled out anywhere
    assert genus_of("[Ruminococcus] gnavus", "", corpus) is None


def test_paper_calls():
    r = lambda pmid, label, genus="Roseburia": {"genus": genus, "pmid": pmid, "label": label}
    calls = paper_calls([r("1", "decreased"), r("1", "decreased"), r("1", "increased"),  # one paper, said three times
                         r("2", "increased"), r("2", "decreased"),
                         r("3", "no_change"), r("3", "no_relation"),
                         r("4", "no_relation"),
                         r("1", "increased", "Dorea")])
    assert calls == {("Roseburia", "1"): "down", ("Roseburia", "2"): "mixed", ("Roseburia", "3"): "no_change", ("Dorea", "1"): "up"}


def test_genus_table():
    rows = [{"genus": "Roseburia", "pmid": str(i), "label": "decreased"} for i in range(9)] + \
           [{"genus": "Roseburia", "pmid": "9", "label": "increased"}, {"genus": "Dorea", "pmid": "1", "label": "no_relation"}]
    t = genus_table(rows)
    assert (t["Roseburia"]["papers_up"], t["Roseburia"]["papers_down"], t["Roseburia"]["direction"]) == (1, 9, "down")
    assert t["Roseburia"]["sign_test_p"] == float(f"{binomtest(1, 10).pvalue:.3g}") < 0.05
    assert t["Dorea"]["direction"] == "none" and t["Dorea"]["sign_test_p"] == "" and t["Dorea"]["rows"] == 1
    tie = genus_table([{"genus": "Dorea", "pmid": "1", "label": "increased"}, {"genus": "Dorea", "pmid": "2", "label": "decreased"}])
    assert tie["Dorea"]["direction"] == "tie"


def test_bh_q():
    r = lambda g, up, down: [{"genus": g, "pmid": f"{g}{i}", "label": "increased" if i < up else "decreased"} for i in range(up + down)]
    t = genus_table(r("A", 0, 9) + r("B", 1, 5) + r("C", 1, 1) + [{"genus": "D", "pmid": "d", "label": "no_relation"}])
    p = sorted((binomtest(k, n).pvalue, g) for g, k, n in [("A", 0, 9), ("B", 1, 6), ("C", 1, 2)])
    q, running = {}, 1.0
    for j in range(len(p), 0, -1):  # Benjamini-Hochberg by hand: q_j = min over i >= j of p_i * m / i
        running = min(running, p[j - 1][0] * len(p) / j)
        q[p[j - 1][1]] = running
    for g in "ABC":
        assert t[g]["bh_q"] == float(f"{q[g]:.3g}") >= t[g]["sign_test_p"]
    assert t["D"]["bh_q"] == "" and genus_table([]) == {}


def test_agreement():
    assert agreement([("up", "up"), ("down", "up"), ("tie", "up"), ("none", "down"), ("not mentioned", "up")]) == (1, 2)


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
