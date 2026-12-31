# Splits a contract into clause-level chunks for searching.
import re
from typing import List, Dict

# A clause starts at the beginning of a line with a number and a heading
# ("1. Title", "10.Title", "1.1 Title") or "Section 3 Title" / "Article IV Title".
# Cross-references such as "Section 3, either party..." do not match.
CLAUSE_START = re.compile(
    r'(?m)^[ \t]*(?=(?:\d{1,2}\.(?:\d+\.?)*\s*[A-Z]'
    r'|(?:[Ss]ection|SECTION|[Aa]rticle|ARTICLE)\s+[\dIVX]+[\s.:\-]+[A-Z]'
    r'|CLAUSE\s+\d+))'
)
NUMBERED = re.compile(r'(\d{1,3})\.')


def _clause_number(section: str, index: int, used: set) -> int:
    """Use the real section number ("10." -> 10); unnumbered text gets a safe id."""
    m = NUMBERED.match(section)
    if m:
        n = int(m.group(1))
    elif index == 0:
        n = 0                      # preamble / title block
    else:
        n = 1000 + index           # unnumbered chunk, cannot collide with real numbers
    if n in used:                  # duplicates (for example 1.1 after 1.) stay unique
        n = 2000 + index
    used.add(n)
    return n


def chunk_by_clauses(text: str, contract_name: str) -> List[Dict]:
    """Split contract text into clauses, one chunk per numbered section."""
    clauses, used = [], set()
    for i, section in enumerate(CLAUSE_START.split(text)):
        section = section.strip()
        # Keep real clauses even when short ("4. RENT."); drop tiny unnumbered fragments
        if len(section) > 100 or NUMBERED.match(section):
            clauses.append({
                "text": section,
                "clause_number": _clause_number(section, i, used),
                "contract": contract_name,
                "char_count": len(section),
            })

    if len(clauses) == 0:
        print(f"No clause markers found in {contract_name}. Using paragraph chunking.")
        clauses = chunk_by_paragraphs(text, contract_name)

    print(f"Found {len(clauses)} clauses in {contract_name}")
    return clauses


def chunk_by_paragraphs(text: str, contract_name: str) -> List[Dict]:
    """Fallback: split on blank lines when no clause markers are found."""
    paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 100]
    return [
        {"text": para, "clause_number": i, "contract": contract_name, "char_count": len(para)}
        for i, para in enumerate(paragraphs)
    ]
