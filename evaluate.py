"""evaluate.py - score the checker on the labelled practice answers.  python evaluate.py [-v]"""
import csv, json, os, sys, datetime as dt
from collections import Counter
import engine

HERE = os.path.dirname(os.path.abspath(__file__))

def load_items(path=None):
    path = path or os.path.join(HERE, "data", "practice_items.jsonl")
    return [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]

def load_labels(path=None):
    path = path or os.path.join(HERE, "data", "practice_labels.csv")
    return {r["claim_id"]: r for r in csv.DictReader(open(path, encoding="utf-8"))}

def run(as_of=None, judge=None):
    corpus = engine.load_corpus(as_of or dt.date(2026, 12, 6))
    index = engine.Index(corpus)
    labels = load_labels()
    rows = []
    for item in load_items():
        ctx = engine.policy_context(item["answer"], corpus)
        for cl in item["claims"]:
            r = engine.check_claim(cl["text"], index, ctx)
            if judge is not None and r.needs_review:
                r = judge(r, corpus, index) or r
            lab = labels[cl["claim_id"]]
            gold = "TRUE" if lab["label"] == "supported" else "FALSE"
            acc = [x for x in lab["acceptable_refs"].split(";") if x]
            ref_ok = None
            if gold == "TRUE":
                ref_ok = all(a in r.refs for a in acc) if r.verdict == "TRUE" else False
            rows.append(dict(id=cl["claim_id"], text=cl["text"], gold=gold, pred=r.verdict, ok=gold == r.verdict,
                             gold_type=lab["error_type"], pred_type=r.reason, refs=r.refs, acc=acc, ref_ok=ref_ok,
                             expl=r.explanation))
    return rows

def summary(rows):
    n = len(rows); ok = sum(r["ok"] for r in rows)
    t = [r for r in rows if r["gold"] == "TRUE"]; f = [r for r in rows if r["gold"] == "FALSE"]
    by = Counter(); tot = Counter()
    for r in f:
        tot[r["gold_type"]] += 1; by[r["gold_type"]] += r["ok"]
    return dict(n=n, correct=ok, accuracy=ok / n,
                true_recall=sum(r["ok"] for r in t) / len(t), false_recall=sum(r["ok"] for r in f) / len(f),
                clause_ok=sum(bool(r["ref_ok"]) for r in t) / len(t),
                by_type={k: (by[k], tot[k]) for k in tot},
                type_match=sum(r["pred_type"] == r["gold_type"] for r in f if r["ok"]) / max(1, sum(r["ok"] for r in f)))

if __name__ == "__main__":
    rows = run()
    s = summary(rows)
    if "-v" in sys.argv:
        for r in rows:
            if not r["ok"] or (r["gold"] == "TRUE" and not r["ref_ok"]):
                print(f'{r["id"]} gold={r["gold"]}/{r["gold_type"]} pred={r["pred"]}/{r["pred_type"]} refs={r["refs"]} acc={r["acc"]}\n   {r["text"]}\n   -> {r["expl"][:200]}')
    print(json.dumps(s, indent=1))
