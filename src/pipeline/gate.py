# Quality gate: answer -> judge -> regenerate once if unfaithful -> flag if still bad.
from src.pipeline.analyzer import answer_legal_question, LEGAL_SYSTEM_PROMPT
from src.llm.groq_client import get_llm_response
from src.utils.faithfulness_claims import score_faithfulness_claims


def score_faithfulness(question, answer, clauses):
    # claim-level judge; one retry if it returns unusable output
    result = score_faithfulness_claims(question, answer, clauses)
    if result["score"] is None:
        result = score_faithfulness_claims(question, answer, clauses)
    if result["score"] is None:
        result["score"] = 0.0
    return result

STRICT_SUFFIX = (
    "\n\nSTRICT MODE: Use ONLY facts stated in the clauses provided. "
    "Do not add general legal knowledge or assumptions. "
    "Cite the clause number for every statement. "
    "If the clauses do not contain the answer, say clearly that the contract does not cover it. "
    "End with one short line suggesting a lawyer."
)


def answer_with_gate(question, contract_name=None, threshold=0.7):
    result = answer_legal_question(question, contract_name)
    clauses = result.get("relevant_clauses", [])
    if not clauses:
        return {**result, "scores": [], "regenerated": False, "low_confidence": True}

    first = score_faithfulness(question, result["answer"], clauses)
    scores = [first["score"]]
    answer, final = result["answer"], first
    regenerated = False

    if first["score"] < threshold:
        regenerated = True
        context = "".join(
            f"\n--- Clause {c['clause_number']} from {c['contract']} ---\n{c['text']}\n"
            for c in clauses
        )
        retry = get_llm_response(
            system_prompt=LEGAL_SYSTEM_PROMPT + STRICT_SUFFIX,
            user_message=f"Clauses:\n{context}\nQuestion: {question}",
            temperature=0.0,
        )
        second = score_faithfulness(question, retry, clauses)
        scores.append(second["score"])
        if second["score"] >= first["score"]:
            answer, final = retry, second

    return {
        **result,
        "answer": answer,
        "faithfulness": final,
        "scores": scores,
        "regenerated": regenerated,
        "low_confidence": final["score"] < threshold,
    }
