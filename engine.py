"""
engine.py - the Hallucination Hunt checker.

Pipeline (all deterministic, no AI needed to produce a verdict):
  1. load_corpus()   parse the 14 policies into numbered clauses and the Amendments Register
                     into replacements; build the *effective* text of every clause for a date.
  2. split_claims()  split an AI-written answer into one claim per sentence.
  3. check_claim()   find the clause that backs the claim, then verify the facts in code:
                     numbers, units, comparators, named bodies, negation, "only", cited section.
                     Verdict TRUE / FALSE + the clause number that proves it.

An optional AI second opinion (llm_judge.py) only runs on borderline claims, and its answer is
re-checked by the same code, so the model can never make a verdict TRUE on its own.
"""
from __future__ import annotations

import datetime as dt
import glob
import math
import os
import re
from dataclasses import dataclass, field

HERE = os.path.dirname(os.path.abspath(__file__))
POLICY_DIR = os.path.join(HERE, "data", "policies")

# --------------------------------------------------------------------------- corpus


@dataclass
class Clause:
    ref: str                      # "2.8"
    policy: int                   # 2
    policy_name: str              # "Tuition Fees and Payments Policy"
    original: str                 # text as issued
    effective: str = ""           # text after amendments that are in force
    amendments: list = field(default_factory=list)   # [A-id] applied to `effective`
    pending: list = field(default_factory=list)      # [A-id] not yet in force on the chosen date
    kind: str = "statement"       # statement | section


@dataclass
class Amendment:
    aid: str
    policy_name: str
    ref: str
    effective_from: dt.date
    old: str
    new: str
    raw: str


@dataclass
class Corpus:
    clauses: dict
    amendments: list
    as_of: dt.date

    def get(self, ref):
        return self.clauses.get(ref)


MONTHS = {m: i for i, m in enumerate(
    ["january", "february", "march", "april", "may", "june", "july", "august", "september",
     "october", "november", "december"], 1)}


def _parse_date(text: str) -> dt.date:
    m = re.search(r"(\d{1,2})\s+([A-Za-z]+)\s+(\d{4})", text)
    return dt.date(int(m.group(3)), MONTHS[m.group(2).lower()], int(m.group(1)))


def parse_amendments(text: str) -> list:
    out = []
    for line in text.splitlines():
        m = re.match(r"\*\*(A\d+)\*\*\s*[—-]\s*(.+?),\s*clause\s*(\d+\.\d+)\.\s*With effect from (.+?),\s*the words\s*"
                     r"[“\"](.+?)[”\"]\s*(?:are|is) replaced by\s*[“\"](.+?)[”\"]", line.strip())
        if m:
            out.append(Amendment(m.group(1), m.group(2).strip(), m.group(3), _parse_date(m.group(4)),
                                 m.group(5), m.group(6), line.strip()))
    return out


def _apply(text: str, old: str, new: str) -> str:
    """Replace the whole words `old` with `new` (first occurrence)."""
    pat = re.compile(r"(?<![\w.])" + re.escape(old) + r"(?![\w])")
    return pat.sub(new, text, count=1)


def load_corpus(as_of: dt.date | None = None, policy_dir: str = POLICY_DIR) -> Corpus:
    as_of = as_of or dt.date.today()
    clauses: dict = {}
    amendments: list = []
    for path in sorted(glob.glob(os.path.join(policy_dir, "*.md"))):
        text = open(path, encoding="utf-8").read()
        if os.path.basename(path).startswith("99_") or "Amendments Register" in text.splitlines()[0]:
            amendments = parse_amendments(text)
            continue
        title = re.match(r"#\s*Mopane University\s*[—-]\s*(.+)", text.splitlines()[0]).group(1).strip()
        number = int(re.search(r"Policy number:\s*(\d+)", text).group(1))
        for line in text.splitlines():
            m = re.match(r"\*\*(\d+\.\d+)\*\*\s+(.*)", line.strip())
            if m:
                clauses[m.group(1)] = Clause(m.group(1), number, title, m.group(2).strip())
        # sections (## 1.1 Purpose + paragraph below)
        for m in re.finditer(r"^##\s+(\d+\.\d+)\s+(.+?)\n\n(.+?)(?=\n\n##|\Z)", text, re.S | re.M):
            ref, head, body = m.groups()
            if ref not in clauses:
                clauses[ref] = Clause(ref, number, title, f"{head}. " + " ".join(body.split()), kind="section")
    for c in clauses.values():
        c.effective = c.original
    for a in sorted(amendments, key=lambda a: a.effective_from):
        c = clauses.get(a.ref)
        if not c:
            continue
        if a.effective_from <= as_of:
            c.effective = _apply(c.effective, a.old, a.new)
            c.amendments.append(a.aid)
        else:
            c.pending.append(a.aid)
    return Corpus(clauses, amendments, as_of)


# --------------------------------------------------------------------------- text helpers

STOP = set("""a an the of to in on at by for from with as is are was were be been being it its this that these those
and or but if then so than too very can will would should shall must may might do does did has have had not no
per each any all also into onto out up over under about after before more most such their there they them he she
his her our your you we who whom which what when where while within without whether""".split())
NEGWORDS = set("barred bar banned prohibited prevented refused cannot".split())  # handled by negation check
# words that carry no checkable fact for this domain
GENERIC = set("""level qualify qualifies eligible entitled may need needs policy policies university mopane student students section says say following key points rule rules
main need know get gets given give""".split())

NUMWORDS = {"zero": 0, "one": 1, "once": 1, "two": 2, "twice": 2, "three": 3, "four": 4, "five": 5, "six": 6,
            "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "fourteen": 14,
            "fifteen": 15, "twenty": 20, "thirty": 30}

# domain-neutral paraphrase groups -> canonical token
SYN = {}
for canon, words in {
    "pay": "pay paid payable paying payment payments settle settled settlement owe owed owing owes charged charge",
    "balance": "balance remaining outstanding rest",
    "due": "due deadline",
    "refund": "refund refunded refunds repay repaid",
    "barred": "barred bar banned prohibited prevented",
    "attempt": "attempt resit resits retake retaken sit sat sitting",
    "leave": "leave leaving exit",
    "report": "report reported reports notify notified",
    "keep": "keep kept retain retained retention stored store",
    "delete": "delete deleted deletion removed remove cleared erased",
    "approve": "approve approved approves approval authorise authorised",
    "lose": "lose loses lost suspended suspend suspension revoked",
    "fine": "fine fines penalty penalties",
    "hour": "hour hours",
    "drill": "drill drills evacuation",
    "award": "award awards awarded awarding grant grants",
    "decide": "decide decided decides decision decisions",
    "request": "request requests apply applies applied application applications submitted submit lodged lodge",
    "borrow": "borrow borrowed borrowing borrows loan loaned",
    "close": "close closes closed closing",
    "open": "open opens opened opening",
    "eligible": "qualify qualifies eligible entitled",
    "must": "must required require requires obliged",
    "income": "income earnings",
    "household": "household home",
    "limit": "limit limits maximum max",
    "read": "read",
    "exam": "exam exams examination examinations",
    "start": "start starts started begin begins began beginning commence commences",
    "valid": "valid lasts lasting validity",
    "final": "final last ultimate",
    "renew": "renew renewed renewal renewals",
    "refer": "refer referred referral go goes sent",
    "receive": "receive received arrive arrives arrived reach",
}.items():
    for w in words.split():
        SYN[w] = canon


def stem(w: str) -> str:
    w = w.lower()
    if w in SYN:
        return SYN[w]
    if w.endswith("ies") and len(w) > 5:
        w = w[:-3] + "y"
    elif re.search(r"(ss|sh|ch|x|z)es$", w):
        w = w[:-2]
    elif w.endswith("ing") and len(w) > 6:
        w = w[:-3]
        if len(w) > 2 and w[-1] == w[-2] and w[-1] not in "aeiouls":
            w = w[:-1]
    elif w.endswith("ed") and len(w) > 5:
        w = w[:-2]
    elif w.endswith("s") and not w.endswith("ss") and len(w) > 3:
        w = w[:-1]
    if w.endswith("e") and len(w) > 4:
        w = w[:-1]
    w = {"monthly": "month", "yearly": "year", "weekly": "week"}.get(w, w)
    return SYN.get(w, w)


def strip_cites(text: str) -> str:
    return re.sub(r"\(\s*(?:Section|Sections|Clause|clause|section)\s+[^)]*\)", " ", text)


def cited_refs(text: str) -> list:
    out = []
    for m in re.finditer(r"(?:Section|Sections|Clause|clause|section)s?\s+(\d+\.\d+(?:\s*(?:,|and|&)\s*\d+\.\d+)*)", text):
        out += re.findall(r"\d+\.\d+", m.group(1))
    return out


def words(text: str) -> list:
    return re.findall(r"[A-Za-z][A-Za-z'’-]*", text)


def content_tokens(text: str) -> list:
    toks = []
    for w in words(strip_cites(text)):
        lw = w.lower().replace("’s", "").replace("'s", "")
        if lw in STOP or lw in GENERIC or lw in NUMWORDS or lw in NEGWORDS:
            continue
        toks.append(stem(lw))
    return toks


# ---- facts that must match exactly -------------------------------------------------

UNIT_MIN = {"minute": 1, "minutes": 1, "hour": 60, "hours": 60, "day": 1440, "days": 1440,
            "week": 10080, "weeks": 10080}
UNIT_NAMES = {"month": "month", "months": "month", "year": "year", "years": "year", "semester": "semester",
              "semesters": "semester", "instalment": "instalment", "instalments": "instalment",
              "installment": "instalment", "installments": "instalment", "item": "item", "items": "item",
              "session": "session", "sessions": "session", "gb": "gb", "mark": "mark", "marks": "mark",
              "character": "char", "characters": "char", "km": "km", "time": "time", "times": "time",
              "word": "word", "words": "word", "script": "script", "scripts": "script",
              "student": "student", "students": "student", "attempt": "attempt"}


def quantities(text: str) -> list:
    """[(value, unit)] for numbers, amounts, percentages, times, durations. unit may be ''."""
    t = strip_cites(text)
    t = re.sub(r"\bno one\b", "nobody", t, flags=re.I)
    t = re.sub(r"\bworking days?\b", "workday", t, flags=re.I)
    out = []
    used = []
    # clock times 17:00
    for m in re.finditer(r"\b(\d{1,2}):(\d{2})\b", t):
        out.append((int(m.group(1)) * 60 + int(m.group(2)), "clock")); used.append(m.span())
    # number tokens (digits or words) followed optionally by a unit
    pat = re.compile(r"(?<![\w.:])(\d+(?:,\d{3})*(?:\.\d+)?)(\s*%|\s*(?:km|gb|GB))?|\b(" + "|".join(NUMWORDS) + r")\b", re.I)
    for m in pat.finditer(t):
        if any(s <= m.start() < e for s, e in used):
            continue
        val = float(m.group(1).replace(",", "")) if m.group(1) else float(NUMWORDS[m.group(3).lower()])
        unit = ""
        if m.group(2):
            unit = m.group(2).strip().lower().replace("gb", "gb")
            unit = "pct" if unit == "%" else unit
        else:
            before = t[max(0, m.start() - 4):m.start()].upper()
            if before.endswith("USD ") or before.endswith("USD"):
                unit = "usd"
            else:
                nxt = re.match(r"\s*([A-Za-z]+)", t[m.end():])
                if nxt:
                    u = nxt.group(1).lower()
                    if u == "workday":
                        unit = "workday"
                    elif u in UNIT_MIN:
                        val, unit = val * UNIT_MIN[u], "min"
                    elif u in UNIT_NAMES:
                        unit = UNIT_NAMES[u]
                    elif re.match(r"\s*[A-Za-z]+\s*(?:[A-Za-z]+\s*)?$", ""):
                        unit = ""
                    # month names => date day-of-month
                    elif u in MONTHS:
                        unit = "date"
        out.append((val, unit)); used.append(m.span())
    # implicit one: "first hour", "a day", "one month" handled above for words; "first hour"
    for m in re.finditer(r"\b(?:first|a|an|per|each|every)\s+(minute|hour|day|week|month|year|semester)\b", t, re.I):
        u = m.group(1).lower()
        if m.group(0).lower().startswith(("first", "a ", "an ")):
            if u in UNIT_MIN:
                out.append((float(UNIT_MIN[u]), "min"))
            else:
                out.append((1.0, UNIT_NAMES.get(u, u)))
    # "week eight" style: unit before number
    for m in re.finditer(r"\bweek\s+(\w+)", t, re.I):
        w = m.group(1).lower()
        v = float(NUMWORDS[w]) if w in NUMWORDS else (float(w) if w.isdigit() else None)
        if v is not None:
            out.append((v, "weekno"))
    return out


def _qmatch(a, b) -> bool:
    (va, ua), (vb, ub) = a, b
    if abs(va - vb) > 1e-9:
        return False
    if ua == ub or not ua or not ub:
        return True
    # "week eight" vs "eight weeks" etc.
    return {ua, ub} <= {"weekno", "min", "week", ""}


def quantities_missing(claim: str, clause: str) -> list:
    cq, kq = quantities(claim), quantities(clause)
    return [q for q in cq if not any(_qmatch(q, k) for k in kq)]


COMP = [("up", r"\b(at least|minimum|no fewer than|no less than|or more|more than|over|above|exceed\w*|greater than|longer than)\b"),
        ("down", r"\b(at most|maximum|no more than|up to|not more than|or fewer|or less|under|below|less than|within|no later than|before|shorter than|lower than)\b")]


def comparator(text: str) -> str:
    t = text.lower()
    found = []
    for name, pat in (COMP[1], COMP[0]):
        if re.search(pat, t):
            found.append(name)
            t = re.sub(pat, " ", t)
    return found[0] if len(found) == 1 else ""


NEG_PAT = re.compile(r"\b(not|no|never|cannot|can't|without|prohibited|barred|banned|refus\w+|unable|none)\b", re.I)


def negated(text: str) -> bool:
    t = strip_cites(text)
    t = re.sub(r"\bno (?:more|later|fewer|less|longer) than\b", " ", t, flags=re.I)
    t = re.sub(r"\b(?:if|when)\s+no\s+one\b", " unless ", t, flags=re.I)
    return bool(NEG_PAT.search(t)) or bool(re.search(r"\bunless\b", t, re.I))


QUALIFIERS = ["only", "always", "never", "automatically", "any", "every", "unlimited", "free", "once"]

# capitalised phrases that name a body / role / place
CAP_SKIP = {"Section", "Mopane", "University", "Policy", "Students", "Student", "Residents", "Candidates",
            "The", "A", "An", "In", "At", "If", "After", "Under", "According", "Staff", "Undergraduates",
            "Applicants", "Failed", "Items", "Records", "Provisional", "Medical", "Research", "Ethics",
            "Accused", "Participants", "Harmful", "False", "Injuries", "Short", "Bursary", "Reasonable"}
DATE_WORDS = set(w.capitalize() for w in MONTHS) | {"Monday", "Tuesday", "Wednesday", "Thursday", "Friday",
                                                    "Saturday", "Sunday", "USD", "ZiG", "ICT", "CCTV", "GB"}


def entities(text: str) -> list:
    """Named bodies/roles such as 'Finance Committee', 'Bursar', 'Chief Security Officer'."""
    t = strip_cites(text)
    t = re.sub(r"Mopane University(?:['’]s)?", "", t)
    t = re.sub(r"\b(?:[A-Z][A-Za-z&]+\s+)+Policy\b", " ", t)
    out = []
    toks = list(re.finditer(r"[A-Za-z][A-Za-z'’-]*", t))
    i = 0
    first_word = toks[0].group(0) if toks else ""
    while i < len(toks):
        w = toks[i].group(0)
        if w[0].isupper() and w not in DATE_WORDS:
            j = i + 1
            phrase = [w]
            while j < len(toks):
                n = toks[j].group(0)
                if n[0].isupper() and n not in DATE_WORDS:
                    phrase.append(n); j += 1
                elif n in ("of", "and", "for") and j + 1 < len(toks) and toks[j + 1].group(0)[0].isupper():
                    phrase.append(n); j += 1
                else:
                    break
            core = [p for p in phrase if p not in ("The", "A", "An")]
            if i == 0 and len(phrase) <= 1:
                pass  # sentence-initial single capitalised word is just grammar
            else:
                ph = " ".join(core).strip()
                if ph and ph not in CAP_SKIP and ph.split()[0] not in CAP_SKIP | {"Students"}:
                    out.append(ph)
                elif ph and len(core) > 1 and core[0] in CAP_SKIP:
                    rest = " ".join(core[1:])
                    if rest and rest not in CAP_SKIP:
                        out.append(rest)
            i = j
        else:
            i += 1
    return out


# --------------------------------------------------------------------------- claim splitting

LEAD_IN = re.compile(r"(says the following|key points of|main rules in|following rules|here (?:is|are) (?:what|the))", re.I)
PREFIX = re.compile(r"^(?:under|according to|in|per)\s+(?:the\s+)?(?:mopane university['’]s\s+)?[^,]*?\bpolicy,\s*", re.I)


def split_claims(answer: str) -> list:
    """One claim per sentence. Drops 'Here are the key points' lead-ins and strips 'Under the X Policy,' prefixes."""
    text = " ".join(answer.split())
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9(])", text)
    out = []
    for p in parts:
        p = p.strip()
        if not p or LEAD_IN.search(p) and len(content_tokens(PREFIX.sub("", p))) < 6 and not cited_refs(p):
            continue
        p = PREFIX.sub("", p)
        if p:
            out.append(p[0].upper() + p[1:])
    return out


def policy_context(answer: str, corpus: Corpus) -> str:
    names = {c.policy_name for c in corpus.clauses.values()}
    for n in names:
        if n.lower() in answer.lower():
            return n
    return ""


# --------------------------------------------------------------------------- verification

INV_T = 0.55      # below this coverage, nothing in the policies backs the claim
SURE_T = 0.80


@dataclass
class Result:
    claim: str
    verdict: str                 # TRUE | FALSE
    refs: list                   # clause numbers (and amendment ids) that prove it
    clause_text: str             # the clause wording, in force
    reason: str                  # supported | wrong_value | superseded | misattributed | invented
    explanation: str
    confidence: float
    needs_review: bool = False
    nearest: str = ""            # nearest clause for invented claims
    cited: list = field(default_factory=list)
    evidence: list = field(default_factory=list)   # extra proof lines (original wording etc.)


class Index:
    def __init__(self, corpus: Corpus):
        self.c = corpus
        self.docs = {}
        for ref, cl in corpus.clauses.items():
            toks = (set(content_tokens(cl.effective)) | set(content_tokens(cl.original))
                    | set(content_tokens(cl.policy_name)))
            self.docs[ref] = toks
        df = {}
        for toks in self.docs.values():
            for t in toks:
                df[t] = df.get(t, 0) + 1
        n = len(self.docs)
        self.idf = {t: math.log((n + 1) / (d + 0.5)) + 0.3 for t, d in df.items()}
        self.default_idf = math.log(n + 1) + 0.3

    def weight(self, t):
        return self.idf.get(t, self.default_idf)

    def coverage(self, claim_toks, ref) -> float:
        if not claim_toks:
            return 0.0
        doc = self.docs[ref]
        tot = sum(self.weight(t) for t in claim_toks)
        got = sum(self.weight(t) for t in claim_toks if t in doc)
        return got / tot if tot else 0.0


def _slot_failures(claim: str, text: str) -> list:
    """What in the claim is NOT backed by `text`. Empty list => facts line up."""
    bad = []
    miss = quantities_missing(claim, text)
    if miss:
        bad.append("value: " + ", ".join(_fmt_q(q) for q in miss))
    for e in entities(claim):
        if e.lower() not in text.lower():
            bad.append(f"body/role: {e}")
    cc, kc = comparator(strip_cites(claim)), comparator(text)
    if quantities(claim) and cc and kc and cc != kc:
        bad.append(f"direction: '{cc}' vs '{kc}'")
    if negated(claim) != negated(text):
        bad.append("negation differs")
    low = text.lower()
    for q in ("only", "always", "never", "automatically"):
        if re.search(rf"\b{q}\b", claim.lower()) and not re.search(rf"\b{q}\b", low):
            if q == "only" and re.search(r"\bonly\b", claim.lower()) and "once" in low:
                continue
            bad.append(f"qualifier '{q}' not in clause")
    return bad


def _fmt_q(q):
    v, u = q
    v = int(v) if float(v).is_integer() else v
    if u == "min":
        return f"{v} minutes"
    return f"{v}{'%' if u == 'pct' else (' ' + u if u and u not in ('weekno', 'clock') else '')}"


def check_claim(claim: str, index: Index, context_policy: str = "") -> Result:
    corpus = index.c
    toks = [t for t in content_tokens(claim)]
    cites = cited_refs(claim)
    scores = []
    for ref, cl in corpus.clauses.items():
        s = index.coverage(toks, ref)
        if context_policy and cl.policy_name == context_policy:
            s += 0.02
        if ref in cites:
            s += 0.06
        if cl.kind == "section":
            s -= 0.04            # prefer real policy statements over boilerplate
        scores.append((s, ref))
    scores.sort(reverse=True)
    best_s, best = scores[0]
    cov = index.coverage(toks, best)
    cl = corpus.clauses[best]

    def refs_for(c):
        return [c.ref] + c.amendments

    def pack(verdict, c, reason, expl, conf, **kw):
        return Result(claim, verdict, refs_for(c) if c else [], c.effective if c else "", reason, expl, conf,
                      cited=cites, **kw)

    if cov < INV_T:
        near = corpus.clauses[best]
        if cov >= 0.45 and near.kind == "statement":      # close to a clause but with a fact that clause does not contain
            ctoks = set(content_tokens(near.effective + " " + near.policy_name))
            extra = sorted({t for t in toks if t not in ctoks})
            return Result(claim, "FALSE", refs_for(near), near.effective, "wrong_value",
                          f"Closest clause {near.ref} says: “{near.effective}” – it does not contain: {', '.join(extra) or 'this detail'}.",
                          0.8, needs_review=True, nearest=f"{near.ref}: {near.effective}", cited=cites)
        return Result(claim, "FALSE", [], "", "invented",
                      "No clause in the 14 policies or the Amendments Register says this.", 1 - cov,
                      nearest=f"{near.ref}: {near.effective}" if near.kind == "statement" else "", cited=cites)

    # candidates: clauses that cover the claim; prefer one whose facts all line up, then the best coverage
    cands = [r for s, r in scores[:8] if s >= best_s - 0.30 and index.coverage(toks, r) >= INV_T]
    verdict = None
    for ref in cands:
        c = corpus.clauses[ref]
        if not _slot_failures(claim, c.effective):
            verdict = ("ok", c, [])
            break
    if verdict is None:
        # nothing matches the in-force wording; does the *original* wording match? => superseded
        for ref in cands:
            c = corpus.clauses[ref]
            if c.amendments and not _slot_failures(claim, c.original):
                am = [a for a in corpus.amendments if a.aid in c.amendments][0]
                r = pack("FALSE", c, "superseded",
                         f"Clause {c.ref} originally said this, but Amendment {am.aid} (from {am.effective_from:%d %B %Y}) "
                         f"replaced “{am.old}” with “{am.new}”. Now: {c.effective}", 0.95)
                r.evidence = [f"Original {c.ref}: {c.original}", f"{am.aid}: {am.raw[len(am.aid) + 6:]}"]
                return r
        c = corpus.clauses[cands[0]] if cands else cl
        bad = _slot_failures(claim, c.effective)
        wrong = pack("FALSE", c, "wrong_value", f"Clause {c.ref} says: “{c.effective}” – the claim differs ({'; '.join(bad)}).",
                     0.9, needs_review=cov < SURE_T)
        return wrong

    _, c, _ = verdict
    if cites and c.ref not in cites:
        # the content is right but the cited section is not the clause that says it
        cited_ok = False
        for r in cites:
            cc = corpus.clauses.get(r)
            if cc and index.coverage(toks, r) >= INV_T and not _slot_failures(claim, cc.effective):
                cited_ok = True
                c = cc
                break
        if not cited_ok:
            cl_txt = "; ".join(f"{r}: {corpus.clauses[r].effective}" for r in cites if r in corpus.clauses) or "no such clause"
            res = pack("FALSE", c, "misattributed",
                       f"The content is in clause {c.ref}, not {', '.join(cites)}. Cited clause says: {cl_txt}", 0.9)
            return res
    expl = f"Clause {c.ref}: {c.effective}"
    if c.amendments:
        am = [a for a in corpus.amendments if a.aid in c.amendments]
        expl += "  [as amended by " + ", ".join(f"{a.aid} (“{a.old}” → “{a.new}”)" for a in am) + "]"
    ccov = index.coverage(toks, c.ref)
    res = pack("TRUE", c, "supported", expl, min(0.99, ccov), needs_review=ccov < SURE_T)
    if c.pending:
        res.evidence.append(f"Pending amendment {', '.join(c.pending)} is not yet in force on {corpus.as_of:%d %B %Y}.")
    return res


def check_answer(answer: str, corpus: Corpus | None = None, index: Index | None = None, judge=None) -> list:
    corpus = corpus or load_corpus()
    index = index or Index(corpus)
    ctx = policy_context(answer, corpus)
    results = []
    for claim in split_claims(answer):
        r = check_claim(claim, index, ctx)
        if judge is not None and r.needs_review:
            r = judge(r, corpus, index) or r
        results.append(r)
    return results
