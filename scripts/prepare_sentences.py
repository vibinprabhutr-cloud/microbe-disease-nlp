"""Build the sentence file you label by hand, and check your labels.

  python scripts/prepare_sentences.py fetch            # PubMed -> data/abstracts.jsonl, data/candidates_all.csv, data/labels_todo.csv
  python scripts/prepare_sentences.py check data/labels.csv
  python scripts/prepare_sentences.py --selftest

Standard library only. NCBI asks scripts to identify themselves: set NCBI_EMAIL
(and optionally NCBI_API_KEY) as environment variables if you want; otherwise only the tool name is sent.
"""
import csv, json, os, random, re, sys, time, urllib.parse, urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/"
QUERY = ('("gut microbiota"[tiab] OR "gut microbiome"[tiab] OR "intestinal microbiota"[tiab] OR "faecal microbiota"[tiab] OR "fecal microbiota"[tiab]) '
         'AND ("Crohn Disease"[mh] OR "Colitis, Ulcerative"[mh] OR "Inflammatory Bowel Diseases"[mh] OR "Colorectal Neoplasms"[mh] OR "Obesity"[mh]) '
         'AND hasabstract[text] AND english[la]')
LABELS = {"increased", "decreased", "no_change", "no_relation", "skip"}
FIELDS = ["row_id", "pmid", "year", "sent_idx", "sentence", "taxon", "disease", "label", "hedged", "notes"]

# Disease mentions -> canonical name. Words match in any case; abbreviations only as upper-case whole words.
DISEASE_RES = [(re.compile(p), n) for p, n in [
    (r"(?i:crohn'?s(?: disease)?)|\bCD\b", "Crohn's disease"),
    (r"(?i:ulcerative colitis)|\bUC\b", "ulcerative colitis"),
    (r"(?i:inflammatory bowel diseases?)|\bIBD\b", "IBD"),
    (r"(?i:colorectal (?:cancer|carcinoma|neoplasms?|adenomas?)|colon cancer)|\bCRC\b", "colorectal cancer"),
    (r"(?i:\bobes(?:e|ity)\b)", "obesity"),
]]
# Taxon names: every phylum-to-genus name in the Crohn's project's gut 16S tables (known_genera.txt, which catches
# Alistipes, Dorea, Dialister...), plus a suffix rule for names not in those tables.
# shortcut: the suffix rule also catches some plants and ordinary words; the labeller marks those "skip".
KNOWN_TAXA = Path(__file__).with_name("known_genera.txt").read_text(encoding="utf-8").split()
TAXON_RE = re.compile(
    r"\b(?:[A-Z]\. [a-z]{3,}"  # F. prausnitzii, E. coli
    r"|(?:[A-Z][a-z]+(?:bacter|bacterium|bacteria|bacteraceae|coccus|cocci|coccaceae|bacillus|bacilli|aceae|ales|ella|ia|ium|ota|etes|monas|spira|vibrio|ides|ichia|plasma)"
    r"|" + "|".join(KNOWN_TAXA) + r")\b"
    # optional species epithet: Latin-style endings only, so "Bacteroides increased" stays "Bacteroides"
    r"(?: (?!(?:this|thus|plus|genus|versus|status|basis|analysis|focus|minus|census)\b)[a-z]{2,}(?:ii|i|ae|us|um|is|ans|ens|ile|ila|ica|ata)\b)?)")
NOT_TAXA = {"India", "Asia", "Australia", "California", "Media", "Criteria", "Bacteria", "Dysbacteria", "Ileum", "Microbiota",
            "Bacterium", "Diarrhoea", "Diarrhea", "Anaemia", "Anemia", "Malaysia", "Indonesia", "Colombia", "Nigeria", "Russia",
            "Austria", "Algeria", "Tunisia", "Ethiopia", "Gambia", "Liberia", "Serbia", "Mongolia", "Cambodia", "Arabia", "Besides"}
# shortcut: regex sentence split; "et al. Name" splits wrongly. Fine for abstracts; use scispaCy if it matters.
SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z(])(?<!\b[A-Z]\.\s)")


def split_sentences(text):
    return [s.strip() for s in SPLIT_RE.split(text) if s.strip()]


def find_taxa(sentence):
    out = []
    for m in TAXON_RE.finditer(sentence):
        t = m.group(0)
        if t.split()[0] not in NOT_TAXA and t not in out:
            out.append(t)
    return out


def find_diseases(sentence):
    """First surface form of each distinct disease, e.g. {'Crohn's disease': 'CD'}."""
    found = {}
    for rx, name in DISEASE_RES:
        m = rx.search(sentence)
        if m and name not in found:
            found[name] = m.group(0)
    return found


def eutils(endpoint, params):
    params = dict(params, tool="microbe_nlp")
    for k, env in (("email", "NCBI_EMAIL"), ("api_key", "NCBI_API_KEY")):
        if os.environ.get(env):
            params[k] = os.environ[env]
    data = urllib.parse.urlencode(params).encode()
    for attempt in range(4):
        try:
            with urllib.request.urlopen(EUTILS + endpoint, data=data, timeout=60) as r:
                return r.read()
        except Exception as e:  # NCBI throttles with 429/5xx; back off and retry
            if attempt == 3:
                raise
            print(f"  retry {endpoint}: {e}")
            time.sleep(3 * (attempt + 1))


def fetch_abstracts(query, retmax):
    ids = json.loads(eutils("esearch.fcgi", {"db": "pubmed", "term": query, "retmax": retmax,
                                            "retmode": "json", "sort": "relevance"}))["esearchresult"]["idlist"]
    print(f"{len(ids)} PubMed IDs")
    out = []
    for i in range(0, len(ids), 200):
        root = ET.fromstring(eutils("efetch.fcgi", {"db": "pubmed", "id": ",".join(ids[i:i + 200]),
                                                    "rettype": "abstract", "retmode": "xml"}))
        for art in root.iter("PubmedArticle"):
            pmid = art.findtext(".//PMID")
            abstract = " ".join("".join(a.itertext()) for a in art.iter("AbstractText"))
            year = art.findtext(".//PubDate/Year") or (art.findtext(".//PubDate/MedlineDate") or "")[:4]
            if abstract:
                out.append({"pmid": pmid, "year": year, "title": "".join(art.find(".//ArticleTitle").itertext()),
                            "abstract": abstract})
        print(f"  fetched {min(i + 200, len(ids))}/{len(ids)}")
        time.sleep(0.4)  # NCBI limit: 3 requests/s without an API key
    return out


def candidate_rows(abstracts):
    rows = []
    for a in abstracts:
        for si, s in enumerate(split_sentences(a["abstract"])):
            taxa, dis = find_taxa(s), find_diseases(s)
            for t in taxa:
                for d in dis.values():
                    rows.append({"pmid": a["pmid"], "year": a["year"], "sent_idx": si, "sentence": s,
                                 "taxon": t, "disease": d, "label": "", "hedged": "", "notes": ""})
    for i, r in enumerate(rows):
        r["row_id"] = i
    return rows


def write_csv(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)


def cmd_fetch(retmax=2000, n_sentences=400, seed=42):
    DATA.mkdir(exist_ok=True)
    cache = DATA / "abstracts.jsonl"
    if cache.exists():  # reuse the download so reruns give the same papers; delete it to refetch
        abstracts = [json.loads(l) for l in open(cache, encoding="utf-8")]
    else:
        abstracts = fetch_abstracts(QUERY, retmax)
        with open(cache, "w", encoding="utf-8") as f:
            for a in abstracts:
                f.write(json.dumps(a, ensure_ascii=False) + "\n")
    rows = candidate_rows(abstracts)
    write_csv(DATA / "candidates_all.csv", rows)
    # Sample whole papers (not single sentences), so a later train/test split by paper is clean.
    by_paper = {}
    for r in rows:
        by_paper.setdefault(r["pmid"], []).append(r)
    pmids = sorted(by_paper)
    random.Random(seed).shuffle(pmids)
    todo, sents = [], set()
    for p in pmids:
        if len(sents) >= n_sentences:
            break
        todo += by_paper[p]
        sents |= {(r["pmid"], r["sent_idx"]) for r in by_paper[p]}
    write_csv(DATA / "labels_todo.csv", todo)
    print(f"{len(abstracts)} abstracts, {len(rows)} candidate rows in {len(by_paper)} papers.\n"
          f"labels_todo.csv: {len(todo)} rows, {len(sents)} sentences, "
          f"{len({r['pmid'] for r in todo})} papers. Copy it to data/labels.csv and start labelling.")


def check_rows(rows):
    """Return a list of problems; empty means the file is valid."""
    problems = []
    for r in rows:
        rid = r.get("row_id", "?")
        if r["label"] and r["label"] not in LABELS:
            problems.append(f"row {rid}: label '{r['label']}' not one of {sorted(LABELS)}")
        if r["hedged"] not in ("", "yes"):
            problems.append(f"row {rid}: hedged must be blank or 'yes'")
        if r["hedged"] == "yes" and r["label"] in ("no_relation", "skip"):
            problems.append(f"row {rid}: hedged must be blank when the label is {r['label']} (no direction to hedge)")
        if r["label"] != "skip":
            for col in ("taxon", "disease"):
                if r[col] not in r["sentence"]:
                    problems.append(f"row {rid}: {col} '{r[col]}' is not written exactly like that in the sentence")
    return problems


def cmd_check(path):
    with open(path, encoding="utf-8-sig") as f:  # Excel adds a BOM
        rows = list(csv.DictReader(f))
    problems = check_rows(rows)
    for p in problems:
        print("PROBLEM", p)
    done = [r for r in rows if r["label"]]
    counts = {l: sum(r["label"] == l for r in done) for l in sorted(LABELS)}
    print(f"{len(done)}/{len(rows)} rows labelled; {len({r['pmid'] for r in done})} papers; "
          f"{sum(r['hedged'] == 'yes' for r in done)} hedged.\nCounts: {counts}")
    sys.exit(1 if problems else 0)


def selftest():
    s = split_sentences("F. prausnitzii was reduced in CD. E. coli was enriched (p<0.05). Et al. stays.")
    assert s[0] == "F. prausnitzii was reduced in CD.", s
    assert len(s) == 3, s
    t = find_taxa("Faecalibacterium prausnitzii and Roseburia were depleted, while Enterobacteriaceae and E. coli rose in India.")
    assert t == ["Faecalibacterium prausnitzii", "Roseburia", "Enterobacteriaceae", "E. coli"], t
    assert find_taxa("Microbial and Differential shifts. Besides, Bacteroides rose.") == ["Bacteroides"]
    assert find_taxa("Akkermansia, Alistipes, Butyricicoccus, and Lactobacillus were selected; Dorea fell.") == [
        "Akkermansia", "Alistipes", "Butyricicoccus", "Lactobacillus", "Dorea"]
    assert find_diseases("in CD and UC patients versus obese controls") == {
        "Crohn's disease": "CD", "ulcerative colitis": "UC", "obesity": "obese"}
    assert find_diseases("the cd4 count") == {}
    rows = candidate_rows([{"pmid": "1", "year": "2020", "abstract": "Roseburia was lower in Crohn's disease. Methods follow."}])
    assert [(r["taxon"], r["disease"]) for r in rows] == [("Roseburia", "Crohn's disease")], rows
    good = dict(rows[0], label="decreased")
    assert check_rows([good]) == []
    assert len(check_rows([dict(good, label="down")])) == 1
    assert len(check_rows([dict(good, taxon="roseburia")])) == 1
    assert check_rows([dict(good, taxon="junk", label="skip")]) == []
    assert check_rows([dict(good, hedged="yes")]) == []
    assert len(check_rows([dict(good, label="no_relation", hedged="yes")])) == 1
    print("selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--selftest"]:
        selftest()
    elif args[:1] == ["fetch"]:
        cmd_fetch()
    elif args[:1] == ["check"] and len(args) == 2:
        cmd_check(args[1])
    else:
        print(__doc__)
