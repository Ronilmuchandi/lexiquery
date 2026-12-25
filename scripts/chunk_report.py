# Reports how the clause chunker behaves on every PDF in data/contracts/
import glob
import os
import statistics

from src.rag.parser import extract_text_from_pdf
from src.rag.chunker import chunk_by_clauses

TINY, HUGE = 200, 3000

print("\n" + "=" * 70)
for path in sorted(glob.glob("data/contracts/*.pdf")):
    name = os.path.basename(path)[:-4]
    try:
        text = extract_text_from_pdf(path)
    except Exception as e:
        print(f"{name}: PARSE ERROR - {e}")
        continue
    if len(text) < 200:
        print(f"{name}: almost no text ({len(text)} chars) - probably scanned")
        continue
    clauses = chunk_by_clauses(text, name)
    sizes = [c["char_count"] for c in clauses]
    if not sizes:
        print(f"{name}: NO CHUNKS")
        continue
    tiny = sum(1 for s in sizes if s < TINY)
    huge = sum(1 for s in sizes if s > TINY * 15)
    smallest = min(clauses, key=lambda c: c["char_count"])
    largest = max(clauses, key=lambda c: c["char_count"])
    print(f"\n{name}")
    print(f"  text: {len(text)} chars | chunks: {len(clauses)} | median size: {int(statistics.median(sizes))}")
    print(f"  tiny (<{TINY}): {tiny} | huge (>{TINY * 15}): {huge} | largest: {largest['char_count']}")
    print(f"  smallest chunk: {smallest['text'][:70]!r}")
print("=" * 70)
