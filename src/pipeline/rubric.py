# =============================================================
# FILE: src/pipeline/rubric.py
# PURPOSE: Rubric-based contract risk scoring.
# The LLM answers fixed questions (0-2 each) and cites a clause.
# CODE adds up the points, so the final score is traceable.
# =============================================================

import json
import re

from src.llm.groq_client import get_llm_response
from src.rag.retriever import collection

CRITERIA = {
    "one_sided": "Obligations or rights are heavily unbalanced between the parties",
    "open_ended_duration": "Obligations last indefinitely or have no clear end date",
    "liability_waiver": "Liability is limited, waived or shifted (indemnity, damage caps)",
    "unclear_termination": "Termination or exit terms are missing, unusual or hard to use",
    "auto_renewal_lock_in": "Automatic renewal or lock-in terms",
    "vague_terms": "Key terms are vague or undefined (for example 'immediately' with no timeframe)",
    "penalties_restrictions": "Penalties, damages or restrictions such as non-compete on a party",
}

RECOMMENDATIONS = {
    "one_sided": "Ask for mutual obligations or a balanced rewrite of the one-sided terms.",
    "open_ended_duration": "Negotiate a fixed end date or a time limit for the obligation.",
    "liability_waiver": "Review the liability limits with a lawyer before signing.",
    "unclear_termination": "Ask for a clear written exit process and notice period.",
    "auto_renewal_lock_in": "Check renewal dates and ask for opt-out or cancellation rights.",
    "vague_terms": "Ask for vague terms to be defined with concrete timeframes or limits.",
    "penalties_restrictions": "Check penalties and restrictions for scope, duration and fairness.",
}

RUBRIC_PROMPT = (
    "You are a contract risk analyst. Score the contract on each criterion below.\n"
    "Scoring: 0 = not present, 1 = present but mild, 2 = present and significant.\n"
    "Judge ONLY from the contract text provided. For each criterion with a score above 0, "
    "give the clause number that supports it. Only use clause numbers that appear in the text.\n\n"
    "Respond with JSON only, no other text, in exactly this shape:\n"
    '{"criteria": {"<key>": {"score": 0, "clause": null, "reason": "short reason"}}}\n\n'
    "Criteria keys:\n"
    + "\n".join(f"- {key}: {desc}" for key, desc in CRITERIA.items())
)


def _extract_json(text):
    """Pull the JSON object out of the model reply."""
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON found in reply")
    return json.loads(text[start:end + 1])


def _level(score):
    if score <= 2:
        return "Very Low"
    if score <= 4:
        return "Low"
    if score <= 6:
        return "Medium"
    if score <= 8:
        return "High"
    return "Very High"


def score_contract_rubric(contract_name):
    """Score a contract 1-10 from a fixed rubric. Python adds up the points."""
    items = collection.get(
        where={"contract": contract_name},
        include=["documents", "metadatas"],
    )
    if not items["documents"]:
        return {"success": False, "error": f"Contract '{contract_name}' not found in database."}

    # Real clause numbers, in order
    pairs = sorted(
        zip(items["metadatas"], items["documents"]),
        key=lambda p: int(p[0]["clause_number"]),
    )
    valid_clauses = {str(m["clause_number"]) for m, _ in pairs}
    contract_text = "".join(
        f"\nClause {m['clause_number']}:\n{d}\n" for m, d in pairs
    )

    raw = get_llm_response(
        system_prompt=RUBRIC_PROMPT,
        user_message="Contract text:\n" + contract_text,
        temperature=0.0,
    )

    try:
        data = _extract_json(raw)["criteria"]
    except Exception as e:
        return {
            "success": False,
            "error": f"Could not parse rubric response: {e}",
            "raw_response": raw,
        }

    total = 0
    breakdown = {}
    red_flags = []
    recommendations = []

    for key, desc in CRITERIA.items():
        item = data.get(key, {})
        if not isinstance(item, dict):
            item = {}
        try:
            score = int(item.get("score", 0))
        except (TypeError, ValueError):
            score = 0
        if score not in (0, 1, 2):
            score = 0

        # Keep only clause numbers that really exist in this contract
        clause = None
        match = re.search(r"\d+", str(item.get("clause", "")))
        if match and match.group() in valid_clauses:
            clause = match.group()

        total += score
        breakdown[key] = {"score": score, "clause": clause, "reason": item.get("reason", "")}

        if score >= 1:
            where = f"Clause {clause}" if clause else "Clause not identified"
            severity = "significant" if score == 2 else "mild"
            red_flags.append(f"{where} ({severity}): {desc}. {item.get('reason', '')}".strip())
            recommendations.append(RECOMMENDATIONS[key])

    max_total = 2 * len(CRITERIA)
    risk_score = 1 + round(total / max_total * 9)

    return {
        "success": True,
        "contract_name": contract_name,
        "risk_score": risk_score,
        "risk_level": _level(risk_score),
        "rubric_total": total,
        "rubric_max": max_total,
        "summary": f"Rubric total {total}/{max_total}; {len(red_flags)} of {len(CRITERIA)} risk criteria triggered.",
        "red_flags": red_flags,
        "recommendations": recommendations,
        "breakdown": breakdown,
        "raw_response": raw,
    }
