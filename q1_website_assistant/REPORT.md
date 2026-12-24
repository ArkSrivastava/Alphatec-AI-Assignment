# Q1 — Website Assistant | Technical Report
**Ark Srivastava · 24 December 2026**

**Approach.** I built a retrieval-augmented generation (RAG) assistant over the public Alphatec website, respecting robots.txt and at least one second between requests. The initial crawl collected 652 pages. Eight core pages were refreshed, HTML block/list boundaries preserved, archives and boilerplate removed, and cleaned content split into overlapping 100-word chunks (20-word overlap). The final index contains 1,070 chunks from 144 retained pages.

CPU all-MiniLM-L6-v2 produces normalized 384-dimensional vectors for cosine retrieval in FAISS. TF-IDF keyword retrieval and reciprocal rank fusion (RRF) combine literal and semantic matches, with a modest official-page preference, source diversity and a provisional 0.22 cosine cutoff. Groq GPT-OSS-20B selects numbered evidence passages for cited answers. Python validates passage identifiers; five-turn history and latest-topic rewriting resolve simple follow-ups. A native LLM tool-calling enquiry agent collects name, email and requirement. Python independently checks these fields and consent, then writes a local CSV only after explicit confirmation. Nothing is sent to Alphatec.

**Alternatives.** Semantic-only retrieval missed specific factual/catalogue queries. RRF avoids combining differently scaled similarity scores. CPU FAISS and a small frozen encoder avoid training or a hosted vector database. Direct REST calls keep the prototype relatively small.

**Measured results (MacBook Air, 24 December 2026).**

| Metric | Original | Updated |
|---|---:|---:|
| Answerable questions | 12/15 | 15/15 |
| Unsupported questions | 5/5 | 5/5 |
| Manually graded total | 17/20 (85%) | 20/20 (100%) |

Hit@3 and Hit@5 both reached 15/15; MRR@5 was 0.967. Nine offline regression tests passed. After removing test-specific guard keywords, all 20 questions were rerun and manually graded. Six supplemental adversarial examples and a five-turn conversation behaved as expected; four formerly blocked prompts reached query rewriting. Generic override and secret-extraction guards remain. The enquiry test rejected an invalid email, made no write before review/consent and wrote exactly one temporary row after confirmation. Rate-limit retries allowed the live tests to complete. Initial failures in brand answers, scope and pronoun resolution motivated the evidence and memory changes.

**Limitations / next steps.** These scores describe a small, reused evaluation set, not general accuracy. The site may be incomplete or internally inconsistent (39+ versus 40+ service centres in the original snapshot). Evidence identifiers confirm source existence, not logical entailment. Query rewriting, cutoff and security defenses remain heuristic; API limits can delay or fail calls. Production use would require an independent test set, stronger validation, secure enquiry storage and privacy controls.
