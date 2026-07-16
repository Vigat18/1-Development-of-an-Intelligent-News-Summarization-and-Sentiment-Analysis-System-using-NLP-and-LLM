# News Summarizer & Sentiment Analyzer

## What This Project Does

This is a web app that analyzes news articles using NLP and AI. You paste in
an article and it gives you:

- **A short summary** of the article
- **The sentiment** (positive or negative)
- **Keywords and named entities** (important people, places, organizations)
- **Answers to questions** you ask about the article

The goal is to help someone quickly understand a long news article without
reading the whole thing, and to let them ask specific questions and get
answers grounded in that article.

## Tech Stack

| Purpose | Tool / Library |
|---|---|
| Web interface | Streamlit |
| Text preprocessing (cleaning, tokenizing) | NLTK |
| Summarization | Transformers — BART (`facebook/bart-large-cnn`) |
| Sentiment analysis | Transformers — DistilBERT (`sst-2`) |
| Keyword extraction | RAKE (`rake-nltk`) |
| Named entity recognition | spaCy (`en_core_web_sm`) |
| Question answering | Claude API (Anthropic), with a local fallback QA model |
| Language | Python |

## Setup

```
!pip install streamlit transformers torch nltk spacy rake-nltk anthropic
!python -m spacy download en_core_web_sm
```

Run this once in Python to set up NLTK:
```python
import nltk
nltk.download('punkt_tab')
nltk.download('stopwords')
```

## Run

```
streamlit run app.py
```

This opens the app in your browser.

## Use

1. Paste a news article (or upload a .txt file).
2. Click "Analyze Article."
3. Check the tabs for the summary, sentiment, and keywords/entities.
4. Type a question about the article and click "Get Answer."

## Notes

- The first run downloads the AI models, so it may be slow. After that, it's faster.
- If you don't provide an Anthropic API key, the Q&A feature still works using a
  simpler local model instead of Claude.
- Long articles are automatically broken into smaller chunks before summarizing.
