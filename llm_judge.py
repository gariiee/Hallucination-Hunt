"""
llm_judge.py - optional AI second opinion from CAIMEx on borderline claims.

The model never has the last word: a TRUE from the model is accepted only if the clause it names
exists AND the code-side fact check (numbers, bodies, direction, negation) passes on that clause.
"""
import json
import re

import engine
import llm

SYSTEM = ("You check one claim against university policy clauses. Answer with JSON only: "
          '{"verdict":"TRUE"|"FALSE","clause":"<number from the list or empty>","why":"<one short sentence>"}. '
          "TRUE only if a listed clause states exactly what the claim says (same numbers, same body, same direction). "
          "A different number, role, deadline or condition makes it FALSE. Ignore your own knowledge; use only the clauses.")


def make_judge(api_key: str, model_name: str = "", generate=None):
    gen = generate or llm.generate
    model_name = model_name or llm.model()

    def judge(res: engine.Result, corpus, index):
        toks = engine.content_tokens(res.claim)
        top = sorted(corpus.clauses, key=lambda r: -index.coverage(toks, r))[:3]
        listing = "\n".join(f"{r}: {corpus.clauses[r].effective}" for r in top)
        prompt = f"Clauses:\n{listing}\n\nClaim: {res.claim}\n"
        try:
            raw = gen(api_key, model_name, prompt, system=SYSTEM, temperature=0.0, max_tokens=200)
            data = json.loads(re.search(r"\{.*\}", raw, re.S).group(0))
        except Exception as err:               # offline, bad key, bad JSON: keep the code verdict
            res.evidence.append(f"AI second opinion unavailable ({type(err).__name__}).")
            return res
        ref = str(data.get("clause", "")).strip()
        clause = corpus.clauses.get(ref)
        verdict = str(data.get("verdict", "")).upper()
        if verdict == "TRUE" and clause and not engine._slot_failures(res.claim, clause.effective):
            out = engine.Result(res.claim, "TRUE", [clause.ref] + clause.amendments, clause.effective, "supported",
                                f"Clause {clause.ref}: {clause.effective}", max(res.confidence, 0.8), cited=res.cited)
            out.evidence = res.evidence + [f"AI agreed and the code re-verified clause {clause.ref}."]
            return out
        if verdict == "FALSE":
            res.verdict = "FALSE"
            res.reason = res.reason if res.reason != "supported" else "wrong_value"
            res.evidence.append("AI second opinion: " + str(data.get("why", ""))[:160])
            res.needs_review = False
        return res
    return judge
