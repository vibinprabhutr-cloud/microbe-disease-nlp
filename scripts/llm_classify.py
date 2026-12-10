"""Step 5: a small open LLM on the same rows: no examples (zero), a few examples (few), then LoRA fine-tuning (lora).

  .venv/Scripts/python scripts/llm_classify.py zero         # results/llm_zero.csv, results/llm_zero_predictions.csv
  .venv/Scripts/python scripts/llm_classify.py few          # up to 2 examples per label from the training papers
  .venv/Scripts/python scripts/llm_classify.py lora         # slow on a laptop CPU; minutes on a Kaggle GPU
  .venv/Scripts/python scripts/llm_classify.py lora_all     # step 7: the saved LoRA model reads every row of data/candidates_all.csv
  .venv/Scripts/python scripts/llm_classify.py --selftest   # tiny random model; downloads only the tokenizer

The model must answer with JSON. Each predictions file keeps the raw answer (for the hallucination and
invalid-output rates in step 6) and a probability for each label (for calibration in step 6).
"""
import copy, csv, json, random, re, sys, tempfile, warnings
from collections import Counter
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, Qwen2Config, Qwen2ForCausalLM, get_linear_schedule_with_warmup

from prepare_sentences import DATA, ROOT
from split_and_baselines import DIRECTIONS, macro_f1, made_up_rows, read_csv
from train_biomedbert import SEED, parts

LLM = "Qwen/Qwen2.5-1.5B-Instruct"  # Apache-2.0
# The labelling guide's label definitions and hard-case rules 1-12 and 14-22, shortened. Keep in step with LABELLING_GUIDE.md.
SYSTEM = """You read one sentence from a PubMed abstract. It names a microbe (the taxon) and a disease.
Decide what the sentence says about the abundance of this taxon in people or animals with this disease, compared with those without it:
- increased: more abundant, enriched or higher in the disease, or rises with disease activity or severity
- decreased: less abundant, depleted or lower in the disease, or falls with disease activity or severity
- no_change: the sentence explicitly says it does not differ
- no_relation: the taxon and disease are both mentioned, but no disease-versus-healthy direction is stated for this taxon
Rules:
- Judge only this taxon; other taxa in the same sentence can go the other way.
- "Higher in CD but not in UC": the CD row is increased and the UC row is no_change.
- Negation such as "was not reduced", "no significant difference" or "the difference was not statistically significant" means no_change.
- Tentative claims ("may be reduced", "tended to be higher") still get their direction.
- "Associated with" without a direction is no_relation.
- A change caused by a treatment (FMT, a drug, a probiotic), or a taxon given as the treatment, is no_relation.
- Animal models count: colitis mice versus healthy mice get a direction; treated versus untreated colitis mice are no_relation.
- One disease versus another disease (CD versus UC) is no_relation.
- Background claims ("previous studies reported depletion of X in CD") get their direction.
- A ratio of two taxa (the Firmicutes/Bacteroidetes ratio) is no_relation for both taxa.
- Remission or inactive disease gives no direction: "associated with remission" and "higher in active disease than in remission" are no_relation.
- "Associated with a lower risk of the disease" is decreased; "associated with a higher risk" is increased.
- "Potential biomarker" or "potentially pathogenic" with no direction stated is no_relation.
- "Causally related to" is no_relation.
- "More prevalent in the disease" is increased; "prevalent in the disease" with no comparison is no_relation.
- An infection with the taxon ("Clostridium difficile infection") is no_relation.
- Higher fluorescent signals (FSS) of the taxon are increased; lower signals are decreased.
- "Alterations in" the taxon is no_relation.
- An intervention group is a treatment, so it is no_relation.
- Use only the sentence, not outside knowledge.
Answer with JSON only, in this form: {"taxon": "<the taxon as written>", "direction": "<increased|decreased|no_change|no_relation>"}"""


def answer(row):
    return json.dumps({"taxon": row["taxon"], "direction": row["label"]})


def user_text(r):
    return f"Sentence: {r['sentence']}\nTaxon: {r['taxon']}\nDisease: {r['disease']}"


def messages(row, shots=()):
    m = [{"role": "system", "content": SYSTEM}]
    for s in shots:
        m += [{"role": "user", "content": user_text(s)}, {"role": "assistant", "content": answer(s)}]
    return m + [{"role": "user", "content": user_text(row)}]


def pick_shots(rows, per_label=2):
    """per_label examples of each label (fewer if the training papers have fewer), drawn at random with a fixed seed."""
    rng = random.Random(SEED)
    pools = [sorted((r for r in rows if r["label"] == d), key=lambda r: r["row_id"]) for d in DIRECTIONS]
    shots = [s for pool in pools for s in rng.sample(pool, min(per_label, len(pool)))]
    rng.shuffle(shots)
    return shots


def parse(text):
    """(taxon, direction) from the model's answer; direction is 'invalid' unless it is one of the four labels."""
    m = re.search(r"\{.*?\}", text, re.S)
    try:
        obj = json.loads(m.group(0)) if m else None
    except json.JSONDecodeError:
        obj = None
    if not isinstance(obj, dict):
        return None, "invalid"
    taxon = obj.get("taxon") if isinstance(obj.get("taxon"), str) else None
    return taxon, obj.get("direction") if obj.get("direction") in DIRECTIONS else "invalid"


def label_probs(model, tokenizer, msgs, taxon):
    """Probability of each label: the model's score for each complete answer, given the row's taxon, as a softmax."""
    text = (tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
            + '{"taxon": ' + json.dumps(taxon) + ', "direction": "')
    base = tokenizer(text, add_special_tokens=False).input_ids
    fulls = [tokenizer(text + d + '"}', add_special_tokens=False).input_ids for d in DIRECTIONS]
    # tokens shared by all four answers; BPE could merge text across the boundary, so do not assume it is all of base
    k = min(next(i for i, (a, b) in enumerate(zip(base + [None], f)) if a != b) for f in fulls)
    dev = model.device
    with torch.no_grad():
        out = model(input_ids=torch.tensor([fulls[0][:k]], device=dev), use_cache=True)
        first = out.logits[0, -1:].float()
        scores = []
        for f in fulls:
            rest = f[k:]
            logits = first
            if len(rest) > 1:
                more = model(input_ids=torch.tensor([rest[:-1]], device=dev),
                             past_key_values=copy.deepcopy(out.past_key_values)).logits[0].float()
                logits = torch.cat([first, more])
            scores.append(logits.log_softmax(-1)[torch.arange(len(rest), device=dev), torch.tensor(rest, device=dev)].sum())
    return torch.stack(scores).softmax(0).tolist()


def training_example(tokenizer, row):
    """(input ids, labels) for LoRA: the loss is on the answer only, so the prompt's labels are -100."""
    msgs = messages(row)
    prompt = tokenizer.apply_chat_template(msgs, add_generation_prompt=True)
    full = tokenizer.apply_chat_template(msgs + [{"role": "assistant", "content": answer(row)}])
    if full[:len(prompt)] != prompt:
        raise ValueError("chat template: the answer does not follow the prompt")
    return full, [-100] * len(prompt) + full[len(prompt):]


def generate(model, tokenizer, msgs, max_new_tokens=60):
    ids = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=max_new_tokens,
                             do_sample=False, pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def predict_labels(model, tokenizer, rows):
    return [DIRECTIONS[max(range(4), key=p.__getitem__)]
            for p in (label_probs(model, tokenizer, messages(r), r["taxon"]) for r in rows)]


def train_lora(model, tokenizer, fit, val, lr=2e-4, batch=4, epochs=3):
    """Train the LoRA weights for a fixed number of epochs and keep the epoch with the best validation macro-F1.
    Returns validation macro-F1 per epoch."""
    torch.manual_seed(SEED)
    # recompute activations in the backward pass instead of storing them: same gradients, far less GPU memory (16 GB on Kaggle)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    examples = [training_example(tokenizer, r) for r in fit]
    params = [p for p in model.parameters() if p.requires_grad]
    steps = epochs * -(-len(examples) // batch)
    opt = torch.optim.AdamW(params, lr=lr)
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * steps), steps)
    order = torch.Generator().manual_seed(SEED)
    dev, pad = model.device, tokenizer.pad_token_id
    history, best = [], None
    for epoch in range(epochs):
        model.train()
        for idx in torch.randperm(len(examples), generator=order).split(batch):
            b = [examples[i] for i in idx.tolist()]
            n = max(len(x) for x, _ in b)
            loss = model(input_ids=torch.tensor([x + [pad] * (n - len(x)) for x, _ in b], device=dev),
                         attention_mask=torch.tensor([[1] * len(x) + [0] * (n - len(x)) for x, _ in b], device=dev),
                         labels=torch.tensor([y + [-100] * (n - len(y)) for _, y in b], device=dev)).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
        model.eval()
        f1 = macro_f1([r["label"] for r in val], predict_labels(model, tokenizer, val))
        print(f"epoch {epoch + 1}: validation macro-F1 {f1:.3f}", flush=True)
        if not history or f1 > max(history):
            best = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        history.append(f1)
    with torch.no_grad():
        for n, p in model.named_parameters():
            if n in best:
                p.copy_(best[n])
    return history


def predict_rows(model, tokenizer, rows, part, shots=()):
    """One output row per input row: the raw answer, its parsed label and taxon, and a probability per label."""
    preds = []
    for i, r in enumerate(rows):
        msgs = messages(r, shots)
        raw = generate(model, tokenizer, msgs)
        taxon, pred = parse(raw)
        probs = label_probs(model, tokenizer, msgs, r["taxon"])
        preds.append({"row_id": r["row_id"], "pmid": r["pmid"], "part": part, "gold": r.get("label", ""), "pred": pred,
                      "taxon_out": taxon or "", "raw": raw, **{f"prob_{d}": round(p, 6) for d, p in zip(DIRECTIONS, probs)}})
        if (i + 1) % 20 == 0 or i + 1 == len(rows):
            print(f"{part}: {i + 1}/{len(rows)} rows", flush=True)
    return preds


def load_llm():
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    print(f"{LLM} on {dev} ({dtype})", flush=True)
    return AutoModelForCausalLM.from_pretrained(LLM, torch_dtype=dtype).to(dev), AutoTokenizer.from_pretrained(LLM)


def write_rows(path, rows):
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_all(out=ROOT / "results", adapter=ROOT / "models" / "qwen_lora"):
    """Step 7: the LoRA model saved by `lora` reads every candidate row, labelled or not."""
    from peft import PeftModel
    if not (adapter / "adapter_config.json").exists():
        raise ValueError(f"{adapter} is missing: run `lora` first")
    rows = read_csv(DATA / "candidates_all.csv")
    model, tokenizer = load_llm()
    model = PeftModel.from_pretrained(model, adapter).eval()
    write_rows(out / "llm_lora_all_predictions.csv", predict_rows(model, tokenizer, rows, "all"))
    print(f"wrote {out / 'llm_lora_all_predictions.csv'}: {len(rows)} rows")


def cmd(mode, out=ROOT / "results"):
    from peft import LoraConfig, get_peft_model
    fit, val, test = parts()
    model, tokenizer = load_llm()
    shots = pick_shots(fit) if mode == "few" else ()
    history = []
    if mode == "lora":
        model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, task_type="CAUSAL_LM",
                                                 target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]))
        history = train_lora(model, tokenizer, fit, val)
        model.save_pretrained(ROOT / "models" / "qwen_lora")
    model.eval()
    preds = predict_rows(model, tokenizer, val, "val", shots) + predict_rows(model, tokenizer, test, "test", shots)
    t = [p for p in preds if p["part"] == "test"]
    f1 = macro_f1([p["gold"] for p in t], [p["pred"] for p in t])
    invalid = sum(p["pred"] == "invalid" for p in t) / len(t)
    write_rows(out / f"llm_{mode}_predictions.csv", preds)
    with open(out / f"llm_{mode}.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([("model", "mode", "lora_val_f1_per_epoch", "test_macro_f1", "test_invalid_rate"),
                                 (LLM, mode, " ".join(f"{h:.3f}" for h in history), round(f1, 4), round(invalid, 4))])
    print(f"{mode}: test macro-F1 {f1:.3f}; invalid answers {invalid:.1%}")


def tiny_llm():
    tokenizer = AutoTokenizer.from_pretrained(LLM)
    torch.manual_seed(SEED)
    model = Qwen2ForCausalLM(Qwen2Config(vocab_size=len(tokenizer), hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096))
    return model.eval(), tokenizer


def row(i, sentence, label, taxon="Roseburia", disease="CD"):
    return {"row_id": str(i), "pmid": str(i), "sentence": sentence, "taxon": taxon, "disease": disease, "label": label}


def test_parse():
    assert parse('{"taxon": "Roseburia", "direction": "decreased"}') == ("Roseburia", "decreased")
    assert parse('Sure! ```json\n{"taxon": "E. coli", "direction": "increased"}\n```') == ("E. coli", "increased")
    assert parse('{"taxon": "Roseburia", "direction": "lower"}') == ("Roseburia", "invalid")  # not one of the labels
    assert parse('{"direction": "no_change"}') == (None, "no_change")
    assert parse("Roseburia was decreased.") == (None, "invalid")
    assert parse('{"taxon": "Roseburia", "direction": ') == (None, "invalid")


def test_messages_and_shots():
    pool = made_up_rows(30)
    shots = pick_shots(pool)
    assert sorted(r["label"] for r in shots) == sorted(DIRECTIONS * 2) and all(s in pool for s in shots)
    assert pick_shots(pool) == shots  # same examples every run
    one = [r for r in pool if r["label"] != "no_change"] + [next(r for r in pool if r["label"] == "no_change")]
    assert Counter(r["label"] for r in pick_shots(one)) == {"increased": 2, "decreased": 2, "no_change": 1, "no_relation": 2}
    m = messages(row(1, "Roseburia was lower in CD.", "decreased"), shots)
    assert [x["role"] for x in m] == ["system"] + ["user", "assistant"] * len(shots) + ["user"]
    assert "Roseburia was lower in CD." in m[-1]["content"] and "decreased" not in m[-1]["content"]
    assert json.loads(m[2]["content"]) == {"taxon": shots[0]["taxon"], "direction": shots[0]["label"]}


def test_label_probs_match_full_scoring():
    model, tokenizer = tiny_llm()
    msgs = messages(row(1, "Roseburia was lower in CD.", ""))
    probs = label_probs(model, tokenizer, msgs, "Roseburia")
    assert len(probs) == 4 and abs(sum(probs) - 1) < 1e-5
    # the same numbers, scored the slow way: each full answer on its own
    text = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False) + '{"taxon": "Roseburia", "direction": "'
    base = tokenizer(text, add_special_tokens=False).input_ids
    fulls = [tokenizer(text + d + '"}', add_special_tokens=False).input_ids for d in DIRECTIONS]
    k = min(next(i for i, (a, b) in enumerate(zip(base + [None], f)) if a != b) for f in fulls)
    scores = []
    for ids in fulls:
        with torch.no_grad():
            logp = model(torch.tensor([ids])).logits[0].log_softmax(-1)
        scores.append(sum(logp[i - 1, ids[i]] for i in range(k, len(ids))))
    slow = torch.stack(scores).softmax(0).tolist()
    assert all(abs(a - b) < 1e-4 for a, b in zip(probs, slow)), (probs, slow)


def test_training_example_masks_prompt():
    _, tokenizer = tiny_llm()
    r = row(1, "Roseburia was lower in CD.", "decreased")
    ids, labels = training_example(tokenizer, r)
    assert len(ids) == len(labels) and labels[0] == -100
    assert tokenizer.decode([t for t in labels if t != -100]) == answer(r) + "<|im_end|>\n"


def test_lora_training():
    """A random tiny model cannot learn the task through LoRA alone, so check the mechanics: the loss on the answer
    falls, only LoRA weights move, and the best epoch's weights are the ones kept."""
    global SYSTEM
    from peft import LoraConfig, get_peft_model
    data = [row(i, f"Roseburia was {('lower', 'higher')[i % 2]} in CD.", ("decreased", "increased")[i % 2]) for i in range(12)]
    model, tokenizer = tiny_llm()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    full_system, SYSTEM = SYSTEM, "Answer with JSON."  # short prompt so the test runs in seconds
    try:
        def loss():
            with torch.no_grad():
                return sum(model(input_ids=torch.tensor([x]), labels=torch.tensor([y])).loss.item()
                           for x, y in (training_example(tokenizer, r) for r in data[:8]))
        frozen = {n: p.clone() for n, p in model.named_parameters() if not p.requires_grad}
        before = loss()
        history = train_lora(model, tokenizer, data[:8], data[8:], lr=1e-2, batch=4, epochs=3)
        assert len(history) == 3 and loss() < before, (before, loss())
        assert all(torch.equal(p, frozen[n]) for n, p in model.named_parameters() if n in frozen)
        assert macro_f1([r["label"] for r in data[8:]], predict_labels(model, tokenizer, data[8:])) == max(history)
    finally:
        SYSTEM = full_system


def test_saved_adapter_reloads():
    """lora_all reloads the adapter that lora saved; it must give the same answers as the model in memory."""
    from peft import LoraConfig, PeftModel, get_peft_model
    model, tokenizer = tiny_llm()
    model = get_peft_model(model, LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                                             task_type="CAUSAL_LM"))
    with torch.no_grad():
        for n, p in model.named_parameters():
            if "lora_B" in n:
                p.normal_(0, 0.5)  # B starts at zero, which would make any adapter look like no adapter
    model.eval()
    msgs = messages(row(1, "Roseburia was lower in CD.", ""))
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        base, _ = tiny_llm()
        assert label_probs(base, tokenizer, msgs, "Roseburia") != label_probs(model, tokenizer, msgs, "Roseburia")
        again = PeftModel.from_pretrained(base, d).eval()
        assert all(abs(a - b) < 1e-5 for a, b in zip(label_probs(model, tokenizer, msgs, "Roseburia"),
                                                     label_probs(again, tokenizer, msgs, "Roseburia")))
    rows = [{k: v for k, v in row(i, "Roseburia was lower in CD.", "").items() if k != "label"} for i in range(2)]
    out = predict_rows(again, tokenizer, rows, "all")
    assert [o["row_id"] for o in out] == ["0", "1"] and all(o["gold"] == "" and o["part"] == "all" for o in out)


def selftest():
    warnings.simplefilter("ignore")
    for t in (test_parse, test_messages_and_shots, test_label_probs_match_full_scoring, test_training_example_masks_prompt,
              test_lora_training, test_saved_adapter_reloads):
        t()
    print("selftest ok")


if __name__ == "__main__":
    args = sys.argv[1:]
    try:
        if args == ["--selftest"]:
            selftest()
        elif len(args) == 1 and args[0] in ("zero", "few", "lora"):
            cmd(args[0])
        elif args == ["lora_all"]:
            cmd_all()
        else:
            print(__doc__)
    except ValueError as e:
        sys.exit(f"STOP: {e}")
