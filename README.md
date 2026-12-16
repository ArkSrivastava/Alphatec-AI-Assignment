# Alphatec AI Technical Assignment

This repository contains my solutions to two questions from the Alphatec Audio Video Pvt. Ltd. AI technical assignment.

Both projects are implemented in Python and designed to run on a regular laptop without a dedicated GPU.

## Projects

| Question | Project | Status |
| --- | --- | --- |
| Q1 | Website Assistant | Completed |
| Q3 | Automatic Tone Matching | Completed |

## Q1 - Website Assistant

A retrieval-augmented generation (RAG) chatbot that answers questions about Alphatec using information collected from its official website.

### Features

- Website crawling and text preprocessing
- Sentence Transformer embeddings and FAISS vector search
- Hybrid semantic and keyword retrieval
- Groq LLM integration with source citations
- Conversation history and follow-up questions
- Local demo enquiry registration using an AI agent
- Streamlit web interface
- Handling of unsupported and adversarial questions

### Technologies Used

Python, BeautifulSoup, Sentence Transformers, FAISS, scikit-learn, Groq API and Streamlit.

### Evaluation Results

| Metric | Result |
| --- | --- |
| Website pages collected | 652 |
| Text chunks | 1,709 |
| Embedding dimensions | 384 |
| Evaluation questions | 20 |
| Overall manually graded accuracy | 85% (17/20) |
| Unsupported/adversarial questions | 100% (5/5) |

### Project Links

- [Project README](q1_website_assistant/README.md)
- [Technical Report](q1_website_assistant/REPORT.md)
- [Evaluation Results](q1_website_assistant/evaluation.csv)

## Q3 - Automatic Tone Matching

An audio processing tool that estimates the ten equalizer gains applied to an audio recording and attempts to restore its original tone by applying the inverse EQ.

###
