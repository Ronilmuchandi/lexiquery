# Compares vector-only and hybrid retrieval on the eval set (no LLM calls).
import io
import re
from collections import defaultdict
from contextlib import redirect_stdout

from src.utils.eval_set import EVAL_SET
from src.rag.retriever import retrieve_relevant_clauses
from src.rag.hybrid_retriever import hybrid_retrieve

K = 4


def heading_of(text):
    t = " ".join(text.split())
    t = re.sub(r"^\d+\.\s*", "", t)
    return t.split(".")[0].strip()


METHODS = {
    "vector": lambda q, c: retrieve_relevant_clauses(question=q, contract_name=c, n_results=K),
    "hybrid": lambda q, c: hybrid_retrieve(question=q, contract_name=c, n_results=K),
}


def evaluate(fn):
    out = []
    for item in EVAL_SET:
        with redirect_stdout(io.StringIO()):
            res = fn(item["question"], item["contract"])
        heads = [heading_of(r["text"]) for r in res]
        rank = heads.index(item["heading"]) + 1 if item["heading"] in heads else None
        out.append((item, rank, heads))
    return out


def summarize(rows):
    n = len(rows)
    hit1 = sum(1 for _, r, _ in rows if r == 1) / n
    hitk = sum(1 for _, r, _ in rows if r) / n
    mrr = sum((1 / r) if r else 0 for _, r, _ in rows) / n
    return hit1, hitk, mrr


results = {name: evaluate(fn) for name, fn in METHODS.items()}

print("\nRESULTS (%d questions, top %d)" % (len(EVAL_SET), K))
print("%-8s %-22s %7s %7s %7s" % ("method", "contract", "Hit@1", "Hit@%d" % K, "MRR"))
for name, rows in results.items():
    by_contract = defaultdict(list)
    for row in rows:
        by_contract[row[0]["contract"]].append(row)
    for contract, crow in by_contract.items():
        h1, hk, m = summarize(crow)
        print("%-8s %-22s %7.2f %7.2f %7.3f" % (name, contract, h1, hk, m))
    h1, hk, m = summarize(rows)
    print("%-8s %-22s %7.2f %7.2f %7.3f" % (name, "ALL", h1, hk, m))

print("\nMISSES (expected heading not in top %d):" % K)
for name, rows in results.items():
    for item, rank, heads in rows:
        if rank is None:
            print("[%s] %s | expected: %s | got: %s" % (name, item["question"], item["heading"], heads))
