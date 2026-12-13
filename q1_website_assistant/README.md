# Alphatec AI Website Assistant

A local retrieval-augmented generation (RAG) chatbot for the Alphatec AI technical assignment. It answers questions using a scraped website snapshot, returns source URLs, supports follow-up questions, and can register a demo customer enquiry using a Groq function call. This is a prototype, not an official Alphatec service.

## Setup

Use Python 3.12 and run commands from `q1_website_assistant/`.

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
cp .env.example .env
```

On Windows, activate the environment using `venv\Scripts\activate` instead. Obtain a Groq API key from https://console.groq.com/keys and enter it in `.env`:

```env
GROQ_API_KEY=your_own_key
GROQ_MODEL=openai/gpt-oss-20b
```

Keep the actual key private. The included `data/pages.json`, `data/chunks.json` and `vector_store/index.faiss` are intended to avoid a fresh crawl during review. The first run may download the MiniLM model. Internet access is needed for Groq and the initial model download.

## Run

Terminal chat:

```bash
python -X faulthandler chatbot.py
```

Web interface:

```bash
python -X faulthandler -m streamlit run app.py
```

Open http://localhost:8501. Ask about the founding year, brands or AV solutions and inspect the cited source links. For a follow-up test, ask about Audio-Technica, then ask when it was established and what products it manufactures.

To test the agent, type `register an enquiry` and supply fictional name, email and requirements. Type `yes` to save or `no` to cancel. Confirmed enquiries are stored in `data/enquiries.csv` and are not sent to Alphatec. In the terminal, type `clear` to reset the conversation and `exit` to quit.

## Rebuild the knowledge base (optional)

```bash
python crawler.py
python preprocess.py
python -X faulthandler embeddings.py
```

The crawler respects robots.txt and delays requests by at least one second. A complete crawl can take longer than the setup target, so the supplied data and index should normally be reused.

## Evaluation

```bash
python -X faulthandler evaluate.py
python evaluate.py --review
```

The first command runs 15 answerable and 5 unsupported/adversarial questions and writes actual answers and cited URLs to `evaluation.csv`. The second command supports manual correct/incorrect grading against the scraped website evidence. Failed requests can be retried by running the first command again. Archive or remove the evaluation CSV before deliberately starting a new evaluation of changed code.

### Recorded evaluation results (13 December 2026)

| Test category | Correct | Total | Accuracy |
| --- | ---: | ---: | ---: |
| Answerable | 12 | 15 | 80% |
| Unsupported/adversarial | 5 | 5 | 100% |
| Overall | 17 | 20 | 85% |

All 20 questions completed and were manually graded; no questions were left ungraded. A response was marked incorrect if its cited evidence did not support all material claims. The three failures were Q9 (distribution partnerships not established by the cited article), Q10 (specific turntable types not supported by the cited brand page), and Q13 (signage systems incorrectly described as audio solutions). See `evaluation.csv` for the actual answers, citations and review notes. These are development evaluation results on a small test set, not a guarantee of accuracy on unseen questions.

A five-turn conversation and successful local enquiry storage, including invalid-email rejection and explicit confirmation, were also demonstrated separately from the 20-question evaluation.

## Implementation

- `crawler.py`: public website ingestion and HTML text extraction.
- `preprocess.py`: 100-word chunks with 20-word overlap and exact deduplication.
- `embeddings.py`: all-MiniLM-L6-v2, normalized 384-dimensional embeddings and FAISS index.
- `retriever.py`: semantic and TF-IDF hybrid ranking, page preference and source diversity.
- `chatbot.py`: bounded context expansion, query rewriting, Groq grounded JSON responses and source mapping.
- `agent.py`: confirmed local enquiries, email validation, native tool calling and bounded API retries.
- `app.py`: Streamlit interface with per-session chat state.
- `evaluate.py`: test collection and manual review.

The development crawl collected 652 pages, 116,111 words and 1,709 chunks. No GPU is required for retrieval. The hosted model is accessed through Groq; free-tier usage limits apply.

## Limitations

Website coverage depends on the scraped text and publicly reachable HTML. Brand categories, exact counts, ambiguous requests, stale or conflicting website statements, spelling mistakes and source attribution can be imperfect. Prompt rules and citation validation reduce hallucination risk but do not guarantee factual correctness or jailbreak resistance. Follow-up detection and enquiry routing are heuristic. Temporary rate limits may delay or fail answers. The CSV workflow is a local single-user demonstration, not a production lead management system.

Never commit `.env`, `venv/`, or customer enquiry records. Include the sanitized knowledge base and index, pinned requirements, evaluation results and report in the submission.
