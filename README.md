# ⚖️ LexiQuery: contract Q&A with a quality gate

RAG over legal contracts: upload a PDF, ask questions in plain English, get answers that cite clauses. Version 2 is about **measuring and controlling answer quality**, not adding features.

![Demo](demo/demo.gif)

*(GIF and screenshots below were recorded before v2.)*

## The problem v2 tackles
A RAG app can fail silently at three points. I measured each one.

1. **Did the chunker split the contract correctly?**
2. **Did retrieval find the right clause?**
3. **Is the answer supported by the retrieved clauses?**

## What I measured
1. **Chunker on a real lease (28 sections).** Before: 15 chunks, 5 sections lost (including "4. RENT"), one 11,728-character chunk, and clause numbers off by one. After: 28 chunks whose numbers match the real sections. A second bug split "10." into "1" and "0." on any contract with 10+ clauses. Fixed.
2. **Retrieval, 35 self-written questions over 4 contracts.** Vector: Hit@1 0.89, MRR 0.943. Hybrid (BM25 + vector, RRF): Hit@1 0.80, MRR 0.879. Hit@4 is 1.00 for both because these contracts are short. Vector is the default. Set `RETRIEVAL_MODE=hybrid` to switch.
3. **Risk score repeatability (5 runs, same NDA).** Single-prompt score: 6, 7, 6, 5, 6. Rubric of 7 yes/no criteria, summed in code: 6, 6, 6, 6, 6 (a later run gave 5, so it is steadier, not perfect). A fair vs a one-sided synthetic contract scored 4-5 vs 10.
4. **Faithfulness judge (same answer judged 5 times).** Single-number judge: 0.3 to 0.8. Claim-by-claim judge: 0.83 to 1.0. An answer with 2 invented claims out of 4 scored 0.5 three times, and both invented claims were named.
5. **Cost and latency (logged per call).** A plain answer is about 1k tokens in and 1k out in roughly 2 s. A gated answer is 2 calls, 1.3k-3.6k output tokens, 6-25 s (noisy). Dollar cost is not computed yet.

## Quality gate
Answer, then claim-level judge, then one strict regeneration if the score is below 0.7, then a low-confidence warning if it still fails. A judge failure is reported as "could not verify", never as a bad answer. (An early version truncated the judge's reply and scored good answers 0.0. Fixed with a larger token budget.)

CI runs the retrieval eval on every push and fails if vector Hit@1 drops below 0.80 on the committed contracts.

## Known limits
1. Eval questions were written by me, and 35 is small. Differences of about 0.1 are within noise.
2. Risk scores are repeatable but not calibrated: a standard NDA lands at Medium, and there are no human-labelled scores to check against.
3. The judge is the same model family as the answerer.
4. Long sections with sub-items (lease "Definitions" is about 10k characters) stay one chunk.
5. Scanned PDFs are not supported (no OCR).
6. The Dockerfile has not been re-verified on v2.
7. The real lease and job-offer test PDFs are not in the repo. Synthetic test contracts are in `data/contracts/`.

## Run it
```bash
git clone git@github.com:Ronilmuchandi/lexiquery.git
cd lexiquery
python3.11 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env        # add your GROQ_API_KEY
PYTHONPATH=. python scripts/index_committed.py
PYTHONPATH=. streamlit run app/streamlit_app.py
```
Eval: `EVAL_MIN_HIT1=0.80 PYTHONPATH=. python scripts/run_eval.py`

The model is set in `src/llm/groq_client.py` (currently `openai/gpt-oss-120b` on Groq). Free-tier model lists change: the original `llama-3.3-70b-versatile` was retired and broke the app once.

## Stack
Python 3.11, pypdfium2, sentence-transformers (all-MiniLM-L6-v2), ChromaDB, rank-bm25, Groq, Streamlit, FastAPI, GitHub Actions.

## Author
Ronil Muchandi, MS Data Science & Analytics, University of Missouri. [GitHub](https://github.com/Ronilmuchandi) · [LinkedIn](https://linkedin.com/in/ronil-muchandi-892602187)

Not legal advice.
