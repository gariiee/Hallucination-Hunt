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
.stApp{background:#000}
.stApp::before{content:"";position:fixed;inset:-10% -10% auto -10%;height:95vh;z-index:0;pointer-events:none;opacity:.85;filter:blur(46px);
 background:radial-gradient(40% 55% at 28% 38%,rgba(255,255,255,.34),transparent 70%),radial-gradient(35% 45% at 70% 52%,rgba(255,255,255,.2),transparent 72%),
 radial-gradient(60% 30% at 50% 95%,rgba(255,255,255,.16),transparent 70%);animation:hhdrift 18s ease-in-out infinite alternate}
@keyframes hhdrift{from{transform:translate3d(-3%,0,0) scale(1)}to{transform:translate3d(4%,3%,0) scale(1.12)}}
.block-container{max-width:1040px;padding-top:1.5rem;position:relative;z-index:1}
header[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:rgba(10,10,12,.92)}
.hh-hero{text-align:center;padding:42px 0 18px}
.hh-pill{display:inline-flex;align-items:center;gap:8px;padding:8px 18px;border-radius:999px;background:rgba(255,255,255,.08);border:1px solid rgba(255,255,255,.14);font-size:.9rem;color:#f4f4f5}
.hh-pill i{width:7px;height:7px;border-radius:50%;background:#bbb;display:inline-block}
.hh-hero h1{font-weight:300;font-size:clamp(2.2rem,6vw,4.4rem);line-height:1.08;letter-spacing:-.02em;margin:22px 0 14px;color:#fff;padding:0}
.hh-hero p{color:#c5c5cb;max-width:620px;margin:0 auto;font-size:1.02rem;line-height:1.6}
.hh-btns{display:flex;gap:14px;justify-content:center;margin:24px 0 8px;flex-wrap:wrap}
.hh-btn{padding:11px 24px;border-radius:12px;border:1px solid rgba(255,255,255,.75);background:rgba(0,0,0,.55);color:#fff;font-weight:500;box-shadow:0 0 18px rgba(255,255,255,.12)}
.stButton>button{border-radius:12px;border:1px solid rgba(255,255,255,.75);background:rgba(0,0,0,.6);color:#fff;box-shadow:0 0 18px rgba(255,255,255,.1)}
.stButton>button:hover{background:#fff;color:#000;border-color:#fff}
.stTabs [data-baseweb="tab-list"]{border-bottom:1px solid rgba(255,255,255,.12)}
textarea,[data-baseweb="select"]>div{background:rgba(12,12,14,.85)!important;border-radius:12px!important}
.hh-claim{border:1px solid rgba(255,255,255,.12);border-left:6px solid #777;border-radius:14px;padding:16px 18px;margin:12px 0;background:rgba(14,14,17,.82);backdrop-filter:blur(6px);color:#f1f1f3}
.hh-claim.t{border-left-color:#3ddc97;background:linear-gradient(90deg,rgba(61,220,151,.10),rgba(14,14,17,.82) 40%)}
.hh-claim.f{border-left-color:#ff5d57;background:linear-gradient(90deg,rgba(255,93,87,.12),rgba(14,14,17,.82) 40%)}
.hh-badge{display:inline-block;font-weight:700;letter-spacing:.06em;padding:2px 12px;border-radius:999px;font-size:.8rem;margin-right:8px;color:#000}
.hh-badge.t{background:#3ddc97}.hh-badge.f{background:#ff5d57}
.hh-ref{display:inline-block;font-weight:600;background:rgba(255,255,255,.12);border:1px solid rgba(255,255,255,.2);color:#fff;border-radius:8px;padding:1px 10px;margin-right:6px;font-size:.82rem}
.hh-ref.a{background:rgba(160,120,255,.22);border-color:rgba(160,120,255,.6)}
.hh-quote{margin-top:10px;padding:9px 13px;border-left:2px solid rgba(255,255,255,.55);background:rgba(255,255,255,.06);font-style:italic;color:#e6e6ea}
.hh-why{margin-top:7px;font-size:.9rem;color:#a9a9b3}
.hh-tag{font-size:.75rem;color:#8e8e99;margin-left:6px}
.hh-sum{display:flex;gap:12px;margin:10px 0 4px}.hh-sum div{flex:1;padding:14px;border-radius:14px;text-align:center;font-weight:600;border:1px solid rgba(255,255,255,.12);background:rgba(14,14,17,.8)}
.hh-sum .a{color:#3ddc97}.hh-sum .b{color:#ff5d57}.hh-sum .c{color:#fff}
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

st.markdown("""<div class="hh-hero"><span class="hh-pill"><i></i>Checking AI answers against the rulebook</span>
<h1>Every claim.<br>True or false.<br>With the clause.</h1>
<p>Paste any AI answer about Mopane University's policies. We split it into claims and prove each one against the 14 policies and the 2026 amendments.</p>
</div>""", unsafe_allow_html=True)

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
