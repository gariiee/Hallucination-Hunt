"""Hallucination Hunt - paste an AI answer about Mopane University; every claim is marked TRUE or FALSE with its clause."""
import datetime as dt
import html
import os

import streamlit as st

import engine
import evaluate
import llm
import llm_judge

st.set_page_config(page_title="Hallucination Hunt", page_icon="🔎", layout="wide")

CSS = """
<style>
.block-container{max-width:1080px;padding-top:2rem}
.hh-claim{border:1px solid #d8dde6;border-left:8px solid #999;border-radius:10px;padding:14px 16px;margin:10px 0;background:#fff;color:#1b2430}
.hh-claim.t{border-left-color:#1a9c5b;background:#f2fbf6}.hh-claim.f{border-left-color:#d6342c;background:#fff5f4}
.hh-badge{display:inline-block;font-weight:800;letter-spacing:.04em;padding:2px 12px;border-radius:999px;color:#fff;font-size:.85rem;margin-right:8px}
.hh-badge.t{background:#1a9c5b}.hh-badge.f{background:#d6342c}
.hh-ref{display:inline-block;font-weight:700;background:#1b2430;color:#fff;border-radius:6px;padding:1px 9px;margin-right:6px;font-size:.85rem}
.hh-ref.a{background:#7a4cc2}
.hh-quote{margin-top:8px;padding:8px 12px;border-left:3px solid #1b2430;background:rgba(27,36,48,.06);font-style:italic}
.hh-why{margin-top:6px;font-size:.9rem;color:#46515f}
.hh-tag{font-size:.75rem;color:#6a7685;margin-left:6px}
.hh-sum{display:flex;gap:12px;margin:8px 0 4px}.hh-sum div{flex:1;padding:12px;border-radius:10px;text-align:center;font-weight:700}
.hh-sum .a{background:#e8f5ee;color:#126b3e}.hh-sum .b{background:#fdeceb;color:#a3231c}.hh-sum .c{background:#eef1f6;color:#1b2430}
@media (prefers-color-scheme: dark){.hh-claim{background:#171c24;color:#e8ecf2;border-color:#2c3542}.hh-claim.t{background:#10261b}.hh-claim.f{background:#2a1513}
.hh-why{color:#a9b4c2}.hh-quote{background:rgba(255,255,255,.07)}}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

REASONS = {"supported": "Backed by the policy", "wrong_value": "Wrong value / wrong body", "superseded": "Superseded by an amendment",
           "misattributed": "Right fact, wrong section cited", "invented": "Not in any policy"}


@st.cache_resource
def get_index(as_of: dt.date):
    corpus = engine.load_corpus(as_of)
    return corpus, engine.Index(corpus)


def esc(s):
    return html.escape(str(s))


def render(res: engine.Result, corpus):
    cls = "t" if res.verdict == "TRUE" else "f"
    refs = "".join(f'<span class="hh-ref{" a" if r.startswith("A") else ""}">{"Clause " if not r.startswith("A") else "Amendment "}{esc(r)}</span>' for r in res.refs)
    if not refs and res.nearest:
        refs = f'<span class="hh-tag">no clause says this · nearest {esc(res.nearest.split(":")[0])}</span>'
    quote = ""
    if res.clause_text:
        quote = f'<div class="hh-quote">{esc(res.clause_text)}</div>'
    elif res.nearest:
        quote = f'<div class="hh-quote">Nearest: {esc(res.nearest)}</div>'
    extra = "".join(f'<div class="hh-why">• {esc(e)}</div>' for e in res.evidence)
    review = '<span class="hh-tag">· low confidence, worth a human look</span>' if res.needs_review else ""
    st.markdown(
        f'<div class="hh-claim {cls}"><span class="hh-badge {cls}">{res.verdict}</span>{refs}'
        f'<span class="hh-tag">{esc(REASONS.get(res.reason, res.reason))}</span>{review}'
        f'<div style="margin-top:8px;font-weight:600">{esc(res.claim)}</div>{quote}'
        f'<div class="hh-why">{esc(res.explanation)}</div>{extra}</div>', unsafe_allow_html=True)


# ----------------------------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    as_of = st.date_input("Policies in force on", value=dt.date.today(),
                          help="Amendments only apply from their effective date. Default: today.")
    key = llm.read_key()
    use_ai = st.toggle("AI second opinion (CAIMEx)", value=False, disabled=not key,
                       help="Only used on borderline claims. Code re-checks every AI answer; the AI can never force TRUE.")
    if not key:
        st.caption("Set CAIMEX_API_KEY to enable. The checker works fully without it.")
    st.caption("Mopane University · 14 policies · Amendments Register 2026")

corpus, index = get_index(as_of)
items = evaluate.load_items()

st.title("🔎 Hallucination Hunt")
st.write("Paste any AI answer about Mopane University's policies. Each claim is marked **TRUE** or **FALSE** with the clause that proves it.")

tab_check, tab_score, tab_pol, tab_how = st.tabs(["Check an answer", "Practice score", "Policies", "How it works"])

with tab_check:
    labels = ["(write your own)"] + [f'{i["item_id"]} · {i["question"][:70]}' for i in items]
    pick = st.selectbox("Try a sample AI answer", labels)
    default = "" if pick == labels[0] else items[labels.index(pick) - 1]["answer"]
    text = st.text_area("AI-written answer or a single sentence", value=default, height=170, key=f"ans_{pick}",
                        placeholder="e.g. Late registration attracts a penalty of USD 25.")
    if st.button("Check claims", type="primary") or default:
        if not text.strip():
            st.info("Paste a sentence or an answer first.")
        else:
            judge = llm_judge.make_judge(key) if (use_ai and key) else None
            results = engine.check_answer(text, corpus, index, judge)
            n_t = sum(r.verdict == "TRUE" for r in results)
            st.markdown(f'<div class="hh-sum"><div class="c">{len(results)} claims</div><div class="a">{n_t} TRUE</div>'
                        f'<div class="b">{len(results) - n_t} FALSE</div></div>', unsafe_allow_html=True)
            for r in results:
                render(r, corpus)

with tab_score:
    st.write("The 20 practice answers (84 claims) come with the organisers' labels. This scores the checker against them.")
    rows = evaluate.run(as_of)
    s = evaluate.summary(rows)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Claim accuracy", f'{s["accuracy"]:.1%}', f'{s["correct"]}/{s["n"]}')
    c2.metric("TRUE found", f'{s["true_recall"]:.0%}')
    c3.metric("FALSE caught", f'{s["false_recall"]:.0%}')
    c4.metric("Right clause on TRUE", f'{s["clause_ok"]:.0%}')
    st.caption("Honest note: the checker was built while looking at these 84 claims, so this is an in-sample score. "
               "Separately it was tested on generated claims: every clause quoted verbatim, every number changed, every amended clause in its old wording and a wrong citation on each.")
    st.dataframe([{"claim": r["id"], "text": r["text"], "label": r["gold"], "checker": r["pred"], "refs": ", ".join(r["refs"]),
                   "error type": r["gold_type"] or "-", "checker reason": r["pred_type"], "match": "✓" if r["ok"] else "✗"} for r in rows],
                 width="stretch", hide_index=True)

with tab_pol:
    names = sorted({c.policy_name: c.policy for c in corpus.clauses.values()}.items(), key=lambda x: x[1])
    pol = st.selectbox("Policy", [f"{n}. {t}" for t, n in names])
    num = int(pol.split(".")[0])
    for c in corpus.clauses.values():
        if c.policy == num and c.kind == "statement":
            amended = f"  \n_as amended {', '.join(c.amendments)} — was: {c.original}_" if c.amendments else ""
            pend = f"  \n_pending {', '.join(c.pending)}_" if c.pending else ""
            st.markdown(f"**{c.ref}** {c.effective}{amended}{pend}")
    st.subheader("Amendments Register")
    for a in corpus.amendments:
        live = "in force" if a.effective_from <= as_of else "not yet in force"
        st.markdown(f"**{a.aid}** · clause {a.ref} · from {a.effective_from:%d %b %Y} ({live}): “{a.old}” → “{a.new}”")

with tab_how:
    st.markdown("""
**1. Read the rules.** The 14 policies are split into numbered clauses. The Amendments Register is parsed and applied to the wording, but only if its effective date is on or before the chosen date, so each clause has an *in-force* text.

**2. Split the answer.** One claim per sentence. Lead-ins such as "Here are the key points…" are dropped.

**3. Find the clause.** Each claim is matched to the clause that covers its wording, weighting rare words more.

**4. Check the facts in code, not by opinion.** Numbers and units (90 minutes vs "first hour" = 60), percentages, money, clock times, comparators (at least / no more than), named bodies (Bursar vs Finance Committee), negation, words like *only*, and the cited section number.

**5. Verdict.**
- **TRUE**: the in-force wording says it. Clause number (and amendment id if one changed it) is shown.
- **FALSE · wrong value / body**: nearest clause shown with the real fact.
- **FALSE · superseded**: it matches the *old* wording; the amendment that replaced it is shown.
- **FALSE · misattributed**: the fact is real but the cited section is not where it is.
- **FALSE · not in any policy**: invented.

**AI is optional.** With a CAIMEx key, borderline claims get a second opinion, but the model can never turn a claim TRUE unless the code re-verifies the clause it names. Without a key the app is fully deterministic and repeatable.
""")
