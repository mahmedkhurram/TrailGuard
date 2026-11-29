"""TrailGuard-PK question-answering pipeline.

User question -> KG retrieval / reasoning -> retrieved context -> LLM -> grounded answer + evidence
"""
import re
import time

from kg import load_kg
from llm import chat, settings, LLMError
from prompts import (GROUNDED_SYSTEM, GROUNDED_USER, LLM_ONLY_SYSTEM, LLM_ONLY_USER, INSUFFICIENT_NO_FACTS)
from retriever import Retriever, format_context

_retriever = None


def retriever():
    global _retriever
    if _retriever is None:
        _retriever = Retriever(load_kg())
    return _retriever


def answer_grounded(question, call_llm=True):
    """Returns a dict with the retrieval, the exact prompt, the LLM answer and the evidence used."""
    t0 = time.time()
    r = retriever().retrieve(question)
    context = format_context(r)
    paths = "\n".join(r.paths) if r.paths else "(none)"
    user = GROUNDED_USER.format(context=context or "(no facts)", paths=paths, question=question)
    out = dict(question=question, linked=r.linked, concepts=r.concepts, method=r.method, facts=r.facts,
               aggregates=r.aggregates, paths=r.paths, prompt_system=GROUNDED_SYSTEM, prompt_user=user,
               retrieval_seconds=round(time.time() - t0, 2), model=settings()["model"])
    if r.empty:
        out.update(answer=INSUFFICIENT_NO_FACTS, status="insufficient (no facts retrieved, LLM not called)", cited=[])
        return out
    if not call_llm:
        out.update(answer=None, status="retrieval only", cited=[])
        return out
    try:
        text, info = chat(GROUNDED_SYSTEM, user)
    except LLMError as e:
        out.update(answer=f"[LLM error] {e}", status="llm_error", cited=[])
        return out
    valid = {f["id"] for f in r.facts} | {a["id"] for a in r.aggregates}
    cited = sorted(set(re.findall(r"\b([FA]\d+)\b", text)), key=lambda x: (x[0], int(x[1:])))
    bad = [c for c in cited if c not in valid]
    if text.upper().startswith("INSUFFICIENT EVIDENCE"):
        status = "insufficient (LLM judged the retrieved facts not enough)"
    elif not cited:
        status = "warning: answer cites no facts"
    elif bad:
        status = f"warning: cites unknown fact ids {bad}"
    else:
        status = "grounded"
    out.update(answer=text, status=status, cited=[c for c in cited if c in valid], llm_info=info)
    return out


def answer_llm_only(question):
    try:
        text, info = chat(LLM_ONLY_SYSTEM, LLM_ONLY_USER.format(question=question))
        return dict(question=question, answer=text, llm_info=info, status="llm only")
    except LLMError as e:
        return dict(question=question, answer=f"[LLM error] {e}", status="llm_error")


def evidence_table(res):
    """Split the cited evidence into explicit / inferred / predicted / computed for display."""
    by_id = {f["id"]: f for f in res.get("facts", [])}
    by_id.update({a["id"]: a for a in res.get("aggregates", [])})
    groups = {"EXPLICIT": [], "INFERRED": [], "PREDICTED": [], "COMPUTED": []}
    for c in res.get("cited", []):
        f = by_id[c]
        groups[f["status"]].append(f)
    return groups
