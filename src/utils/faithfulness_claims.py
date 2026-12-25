# Claim-level faithfulness judge.
# The LLM lists claims and marks each supported or not; Python computes the score.
import json
import re

from src.llm.groq_client import get_llm_response

CLAIMS_PROMPT = (
    "You check whether an answer about a contract is supported by the contract clauses provided.\n"
    "1. List every factual claim the answer makes about what the contract says or requires. "
    "Ignore generic advice (for example 'consult a lawyer') and formatting.\n"
    "2. For each claim, set supported to true only if the clauses directly support it, "
    "and false if the clauses do not contain it or contradict it.\n"
    "3. If supported, give the clause number that supports it.\n\n"
    "Respond with JSON only, in exactly this shape:\n"
    '{"claims": [{"claim": "short text", "supported": true, "clause": "3"}]}'
)


def _extract_json(text):
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON found in reply")
    return json.loads(text[start:end + 1])


def score_faithfulness_claims(question, answer, retrieved_clauses):
    valid = {str(c["clause_number"]) for c in retrieved_clauses}
    context = "".join(
        f"\nClause {c['clause_number']}:\n{c['text']}\n" for c in retrieved_clauses
    )
    raw = get_llm_response(
        system_prompt=CLAIMS_PROMPT,
        user_message=f"CLAUSES:\n{context}\nANSWER TO CHECK:\n{answer}",
        temperature=0.0,
        max_tokens=6000,
    )
    try:
        claims = _extract_json(raw)["claims"]
        if not claims:
            raise ValueError("no claims returned")
    except Exception as e:
        return {
            "score": None,
            "error": str(e),
            "n_claims": 0,
            "interpretation": "Judge failed to return usable output",
            "reasoning": str(e),
            "unsupported_claims": [],
        }

    supported = 0
    unsupported = []
    for c in claims:
        match = re.search(r"\d+", str(c.get("clause", "")))
        ok = bool(c.get("supported")) and bool(match) and match.group() in valid
        if ok:
            supported += 1
        else:
            unsupported.append(str(c.get("claim", ""))[:120])

    score = round(supported / len(claims), 2)
    if score >= 0.8:
        label = "Highly faithful - claims grounded in clauses"
    elif score >= 0.6:
        label = "Mostly faithful - some claims not grounded"
    else:
        label = "Low faithfulness - possible hallucination"
    return {
        "score": score,
        "n_claims": len(claims),
        "interpretation": label,
        "reasoning": f"{supported} of {len(claims)} claims supported by the retrieved clauses",
        "unsupported_claims": unsupported,
    }
