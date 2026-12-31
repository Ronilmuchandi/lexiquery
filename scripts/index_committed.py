# Indexes every PDF in data/contracts/ (used by CI and for a fresh local setup).
import glob
import io
import os
from contextlib import redirect_stdout

from src.pipeline.indexer import process_and_index_contract

NAMES = {"Basic-Non-Disclosure-Agreement": "NDA_Basic"}

for path in sorted(glob.glob("data/contracts/*.pdf")):
    base = os.path.basename(path)[:-4]
    name = NAMES.get(base, base)
    with redirect_stdout(io.StringIO()):
        r = process_and_index_contract(path, name)
    print("indexed", name, r["total_clauses"])
