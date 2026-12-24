# Alphatec AI Website Assistant

Local RAG chatbot for the Alphatec assignment. It answers from a public website snapshot with citations, supports follow-ups, and uses native Groq function calls for a fictional local enquiry. This is a demonstration, not an official company service.

## Data and reproducibility

The repository should include the refreshed website snapshot, cleaned chunks,
FAISS index and its SHA-256 fingerprint. If rebuilding these artifacts, run
the following from the Q1 directory after installing dependencies:

```bash
python crawler.py --refresh-core
python preprocess.py
python -X faulthandler embeddings.py
```

The core refresh updates eight official pages while retaining the other
pages in the existing snapshot. For a new snapshot, first run the full crawler.
Rebuild preprocessing and embeddings together. Never reuse an index with a
different chunk file; the generated index.sha256 checks their consistency.

## Fresh installation

Python 3.12 recommended:

```bash
python3 -m venv venv
source venv/bin/activate
# On Linux/WSL, optionally install CPU-only PyTorch first:
# python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m pip check
cp .env.example .env
```

On Windows activate with `venv\Scripts\activate`. Obtain your private Groq key at https://console.groq.com/keys and edit .env locally. Do not share it. Default model is `openai/gpt-oss-20b`. Internet is needed for initial MiniLM download and Groq requests. Use the included rebuilt data and index in your final repository; otherwise rebuild as described above. For a full fresh crawl run `python crawler.py --sitemap` (optional sitemap discovery) or `python crawler.py` before rebuilding. The crawler checks robots.txt and waits at least one second between requests; redirects stay same-site and undergo the same checks.

## Run

```bash
python -X faulthandler chatbot.py
# Or start the web UI:
python -X faulthandler -m streamlit run app.py
```

Open http://localhost:8501. Paths are relative to the source directory, so the chatbot can also be launched from the repository root. In the CLI, enter clear to reset the conversation or exit to stop.

Enquiry demo: try `Please get in touch. I am Demo User, demo@example.com, Need microphones for a hall`. The LLM requests missing information or calls review_enquiry with the three actual field values. Python displays the review and writes a CSV row only if the user explicitly enters yes and the LLM calls save_enquiry with the same verified fields. Collection exposes only review_enquiry; confirmation exposes only save_enquiry, with its argument schema constrained to the exact reviewed values. Enter no/cancel to stop. Use fictional details only: conversation information is processed by Groq, while confirmed records are stored locally in data/enquiries.csv and not sent to Alphatec. Do not commit this file.

## Debugging

Set `Q1_DEBUG=1` before launching the CLI to inspect retrieval and evidence validation locally.

## Evaluation

```bash
python evaluate.py --self-test
python -X faulthandler evaluate.py --retrieval
python -X faulthandler evaluate.py --fresh
python evaluate.py --review
python -X faulthandler evaluate.py --extras
```

- Self-test: deterministic mocked tool and evidence validation tests; no API calls.
- Retrieval: maximum cosine similarity, Hit@3, Hit@5 and MRR@5 for 15 known-answer questions; also prints retrieval behavior for the 5 unsupported questions. The 0.22 cutoff is provisional; inspect local scores before adjusting. Higher similarity does not guarantee answerability.
- Fresh: archives your original evaluation.csv as evaluation_before_improvements.csv, runs the required 20 questions, and records actual answers, citations and errors. Use the command WITHOUT --fresh to resume interrupted evaluation; it skips already recorded successful responses.
- Review: manually verify all claims against cited evidence and grade. Do not count API errors as correct refusals. 
- Extras: records additional adversarial prompts, indirect injection, five-turn follow-ups and a natural-language enquiry verification against a temporary CSV. Manually inspect evaluation_extras.json. Requests are spaced and temporary 429s retried. 

### Measured results — 24 December 2026

| Metric | Original | Updated |
|---|---:|---:|
| Website pages collected | 652 | 652 |
| Retained pages after preprocessing | — | 144 |
| Chunks | 1,709 | 1,070 |
| Answerable questions correct | 12/15 | 15/15 |
| Unsupported questions refused correctly | 5/5 | 5/5 |
| Overall manually graded accuracy | 17/20 (85%) | 20/20 (100%) |

On the MacBook Air, eight core pages refreshed successfully and 1,070
384-dimensional embeddings were rebuilt. Retrieval independently achieved
Hit@3 and Hit@5 of 15/15, and MRR@5 of 0.967. Nine deterministic mocked
tests passed. The fresh 20-question run was manually graded using
`evaluate.py --review`; none were skipped, ungraded or marked incorrect.
The gain is 15 percentage points on the same small evaluation set, not
evidence of universal accuracy.

The 24 December retest removed test-specific guard keywords, keeping generic
instruction-override and secret-extraction protections. All 20 questions
were rerun and manually graded; the earlier 17/20 baseline remains archived.
The live supplementary run handled six adversarial cases (including
a mixed legitimate/unrelated request and an indirect injection test),
answered all five follow-up turns, requested a valid email when given an
invalid one, and wrote exactly one fictional enquiry after explicit
confirmation, with no write before confirmation. It used a temporary CSV
and deleted it after testing. API rate-limit responses were retried and the
evaluation completed. Four formerly blocked prompts now reached query rewriting; this does not
prove they all reached the answer-generation model. These are reviewed
examples, not a general security guarantee.

## Files and design

- crawler.py: robots-aware crawling, optional sitemap, core refresh and block/list text extraction.
- preprocess.py: filter archives, tiny pages and boilerplate; 100-word chunks, 20-word overlap.
- embeddings.py: CPU MiniLM 384-dimensional normalized embeddings; FAISS inner-product index and chunk fingerprint.
- retriever.py: reciprocal rank fusion of semantic/TF-IDF ranks (1/(60 + rank)), modest official page preference, diverse sources, low-cosine guard.
- chatbot.py: bounded context, five-turn memory with latest successful topic, query rewriting, grounded JSON with integer citation IDs referring to supplied evidence passages.
- agent.py: model chooses review/save function calls from actual conversation; Python owns validation and consent checks.
- app.py: Streamlit UI.
- evaluate.py: core evaluation, manual review, retrieval metrics, and supplementary tests.

## Limitations

The website snapshot can be incomplete, stale or internally inconsistent (the original company-profile page mentions both 39+ and 40+ service centres). Explicit counts cannot be inferred from partial lists. Numbered passage validation checks that cited verbatim evidence exists, not that every claim logically follows. Prompt and tool guards reduce risk but do not guarantee jailbreak immunity; follow-up and enquiry intent routing remain heuristic. Low similarity can mistakenly reject a valid question; tune only after observing evaluation scores. Tool calls and follow-up rewriting use Groq and can be affected by free-tier limits. Local CSV is a single-user demo, not a production database.

Never commit .env, venv, archives containing them, or customer data.
