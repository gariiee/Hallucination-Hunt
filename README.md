# Hallucination Hunt

Checks an AI-written answer about Mopane University's policies. Every claim is marked TRUE or FALSE with the clause number that proves it (and the amendment id when the Amendments Register changed the wording).

    pip install -r requirements.txt
    streamlit run app.py          # demo
    python evaluate.py -v         # score on the 20 labelled practice answers
    python -m pytest tests        # 13 tests

**How:** policies -> numbered clauses; Amendments Register applied by effective date -> in-force wording; answer -> one claim per sentence; claim -> best clause; facts (numbers, units, comparators, bodies, negation, "only", cited section) verified in code; verdict + clause.
Verdicts: TRUE, or FALSE as wrong value / body, superseded by an amendment, misattributed section, or not in any policy.

**AI is optional.** With `CAIMEX_API_KEY` set (env var only, never in files) borderline claims get a CAIMEx second opinion; the model cannot make a claim TRUE unless code re-verifies the clause it names. Not tested live from the build sandbox (network blocked); the guard logic is unit-tested with a mocked model.

**Limits:** scored 84/84 on the practice set but that set was visible while building (in-sample). Paraphrases far from a clause's wording may be flagged "low confidence"; the checker splits by sentence, so one sentence holding two facts is judged as one claim.

## Host it (Render, same as Borealis)
1. Create a new GitHub repo (e.g. `Hallucination-Hunt`) and push this folder. Do not commit any API key.
2. Render -> New -> Web Service -> pick the repo -> Runtime: Docker -> Free plan -> Create.
3. Optional: add `CAIMEX_API_KEY` under Environment (only needed for the AI second opinion).
4. Open the Render URL. That is your Project demo URL.
