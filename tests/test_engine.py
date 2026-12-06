import datetime as dt, os, sys, json
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import engine, evaluate, llm_judge

C = engine.load_corpus(dt.date(2026, 12, 6)); IX = engine.Index(C)

def chk(t): return engine.check_claim(t, IX)

def test_corpus_size():
    assert sum(c.kind == "statement" for c in C.clauses.values()) == 112
    assert len(C.amendments) == 12

def test_amendment_applied():
    assert "USD 40" in C.get("1.7").effective and "USD 25" in C.get("1.7").original
    assert C.get("1.7").amendments == ["A1"]

def test_amendment_dates():
    early = engine.load_corpus(dt.date(2026, 2, 1))
    assert "USD 25" in early.get("1.7").effective and early.get("1.7").pending == ["A1"]
    assert "USD 800" not in engine.load_corpus(dt.date(2026, 10, 1)).get("12.5").effective

def test_true_with_amendment():
    r = chk("Late registration attracts a penalty of USD 40.")
    assert r.verdict == "TRUE" and r.refs == ["1.7", "A1"]

def test_superseded():
    r = chk("Late registration attracts a penalty of USD 25.")
    assert r.verdict == "FALSE" and r.reason == "superseded" and "A1" in r.refs

def test_wrong_value_and_body():
    assert chk("The balance of tuition is due by the end of week ten.").verdict == "FALSE"
    r = chk("Payment plans must be approved by the Finance Committee.")
    assert r.verdict == "FALSE" and "2.10" in r.refs

def test_invented():
    r = chk("Students may keep pets in halls of residence.")
    assert r.verdict == "FALSE" and r.reason in ("invented", "wrong_value")

def test_misattributed():
    r = chk("Payment plans allow at most three instalments (Section 2.5).")
    assert r.verdict == "FALSE" and r.reason == "misattributed" and "2.11" in r.refs

def test_split_answer():
    cs = engine.split_claims("Under the Library Services Policy, Short-loan items can only be borrowed for four hours. "
                             "Items can be renewed two times (Section 8.9).")
    assert len(cs) == 2 and cs[0].startswith("Short-loan")

def test_practice_set_perfect():
    s = evaluate.summary(evaluate.run())
    assert s["accuracy"] == 1.0 and s["clause_ok"] == 1.0

def test_verbatim_clauses_true():
    for c in C.clauses.values():
        if c.kind == "statement":
            r = chk(c.effective)
            assert r.verdict == "TRUE" and c.ref in r.refs, c.ref

def test_ai_cannot_force_true():
    # model says TRUE for a clause whose numbers differ: code must refuse
    fake = lambda *a, **k: '{"verdict":"TRUE","clause":"1.7","why":"ok"}'
    j = llm_judge.make_judge("k", "m", generate=fake)
    r = chk("Late registration attracts a penalty of USD 25 and a warning.")
    r.verdict, r.needs_review = "FALSE", True
    out = j(r, C, IX)
    assert out.verdict == "FALSE"

def test_ai_offline_keeps_verdict():
    def boom(*a, **k): raise RuntimeError("offline")
    j = llm_judge.make_judge("k", "m", generate=boom)
    r = chk("Students may keep pets in halls.")
    assert j(r, C, IX).verdict == "FALSE"
