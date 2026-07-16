import re
import os
from functools import lru_cache

def clean_text(text: str) -> str:
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = text.replace("\u200b", "").strip()
    return text

def sentence_tokenize(text: str):
    _ensure_nltk("punkt_tab")
    from nltk.tokenize import sent_tokenize
    return sent_tokenize(text)

def word_tokenize_clean(text: str, remove_stopwords: bool = True):
    _ensure_nltk("punkt_tab")
    _ensure_nltk("stopwords")
    from nltk.tokenize import word_tokenize
    from nltk.corpus import stopwords

    tokens = [t.lower() for t in word_tokenize(text) if t.isalpha()]
    if remove_stopwords:
        stops = set(stopwords.words("english"))
        tokens = [t for t in tokens if t not in stops]
    return tokens

def _ensure_nltk(resource: str):
    import nltk
    try:
        nltk.data.find(f"tokenizers/{resource}")
    except LookupError:
        try:
            nltk.data.find(f"corpora/{resource}")
        except LookupError:
            nltk.download(resource, quiet=True)

def preprocess(text: str) -> dict:
    cleaned = clean_text(text)
    sentences = sentence_tokenize(cleaned)
    tokens = word_tokenize_clean(cleaned)
    return {"cleaned_text": cleaned, "sentences": sentences, "tokens": tokens}

@lru_cache(maxsize=1)
def _load_summarizer():
    from transformers import pipeline
    return pipeline("summarization", model="facebook/bart-large-cnn")

def summarize_text(text: str, max_length: int = 150, min_length: int = 40) -> str:
    text = clean_text(text)
    if not text:
        return ""

    try:
        summarizer = _load_summarizer()
        words = text.split()
        chunk_size = 800
        chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

        summaries = []
        for chunk in chunks:
            out = summarizer(chunk, max_length=max_length, min_length=min_length, do_sample=False)
            summaries.append(out[0]["summary_text"])

        combined = " ".join(summaries)
        if len(chunks) > 1:
            out = summarizer(combined, max_length=max_length, min_length=min_length, do_sample=False)
            combined = out[0]["summary_text"]
        return combined.strip()

    except Exception:
        return _extractive_fallback_summary(text)

def _extractive_fallback_summary(text: str, num_sentences: int = 3) -> str:
    sentences = sentence_tokenize(text)
    if len(sentences) <= num_sentences:
        return text

    tokens = word_tokenize_clean(text)
    freq = {}
    for t in tokens:
        freq[t] = freq.get(t, 0) + 1

    scored = []
    for sent in sentences:
        words = [w.lower() for w in sent.split() if w.isalpha()]
        score = sum(freq.get(w, 0) for w in words) / (len(words) + 1)
        scored.append((score, sent))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:num_sentences]
    top_sents = [s for s in sentences if s in {t[1] for t in top}]
    return " ".join(top_sents)

@lru_cache(maxsize=1)
def _load_sentiment_pipeline():
    from transformers import pipeline
    return pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

def analyze_sentiment(text: str) -> dict:
    text = clean_text(text)
    if not text:
        return {"label": "NEUTRAL", "score": 0.0}

    try:
        clf = _load_sentiment_pipeline()
        words = text.split()
        chunk_size = 400
        chunks = [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)] or [text]

        pos_score, neg_score, n = 0.0, 0.0, 0
        for chunk in chunks:
            result = clf(chunk[:2000])[0]
            n += 1
            if result["label"] == "POSITIVE":
                pos_score += result["score"]
            else:
                neg_score += result["score"]

        if pos_score > neg_score:
            return {"label": "POSITIVE", "score": round(pos_score / n, 3)}
        else:
            return {"label": "NEGATIVE", "score": round(neg_score / n, 3)}

    except Exception:
        return _lexicon_fallback_sentiment(text)

_POSITIVE_WORDS = {"good", "great", "positive", "success", "win", "growth", "gain",
                    "improve", "benefit", "boost", "record", "recovery", "surge", "praise"}
_NEGATIVE_WORDS = {"bad", "crisis", "loss", "decline", "fail", "attack", "death",
                    "war", "conflict", "crash", "drop", "concern", "threat", "criticism"}

def _lexicon_fallback_sentiment(text: str) -> dict:
    tokens = set(word_tokenize_clean(text, remove_stopwords=False))
    pos = len(tokens & _POSITIVE_WORDS)
    neg = len(tokens & _NEGATIVE_WORDS)
    if pos == neg:
        return {"label": "NEUTRAL", "score": 0.5}
    label = "POSITIVE" if pos > neg else "NEGATIVE"
    score = round(max(pos, neg) / (pos + neg), 3)
    return {"label": label, "score": score}

def extract_keywords(text: str, top_n: int = 10):
    try:
        from rake_nltk import Rake
        _ensure_nltk("punkt_tab")
        _ensure_nltk("stopwords")
        r = Rake()
        r.extract_keywords_from_text(clean_text(text))
        phrases = r.get_ranked_phrases()[:top_n]
        return phrases
    except Exception:
        tokens = word_tokenize_clean(text)
        freq = {}
        for t in tokens:
            freq[t] = freq.get(t, 0) + 1
        ranked = sorted(freq.items(), key=lambda x: x[1], reverse=True)
        return [w for w, _ in ranked[:top_n]]

@lru_cache(maxsize=1)
def _load_spacy():
    import spacy
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        from spacy.cli import download
        download("en_core_web_sm")
        return spacy.load("en_core_web_sm")

def extract_entities(text: str) -> dict:
    try:
        nlp = _load_spacy()
        doc = nlp(clean_text(text))
        grouped = {}
        for ent in doc.ents:
            grouped.setdefault(ent.label_, [])
            if ent.text not in grouped[ent.label_]:
                grouped[ent.label_].append(ent.text)
        return grouped
    except Exception:
        return {}

QA_SYSTEM_PROMPT = """You are a factual news assistant. You will be given a news
article and a user question. Answer ONLY using information contained in the
article. If the answer is not present in the article, say clearly that the
article does not mention it. Be concise (2-4 sentences) and do not add
outside knowledge or speculation."""

def answer_question_llm(article: str, question: str, api_key: str = None) -> str:
    api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    if api_key:
        try:
            import anthropic
            client = anthropic.Anthropic(api_key=api_key)
            user_prompt = f"""Article:
\"\"\"
{article[:12000]}
\"\"\"

Question: {question}

Answer strictly based on the article above."""
            resp = client.messages.create(
                model="claude-sonnet-4-5",
                max_tokens=300,
                system=QA_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return resp.content[0].text.strip()
        except Exception as e:
            return _extractive_qa_fallback(article, question, error=str(e))

    return _extractive_qa_fallback(article, question)

@lru_cache(maxsize=1)
def _load_extractive_qa():
    from transformers import pipeline
    return pipeline("question-answering", model="distilbert-base-cased-distilled-squad")


def _extractive_qa_fallback(article: str, question: str, error: str = None) -> str:
    prefix = ""
    if error:
        prefix = "[LLM call unavailable, using local extractive QA model] "
    try:
        qa = _load_extractive_qa()
        result = qa(question=question, context=article[:4000])
        return f"{prefix}{result['answer']} (confidence: {result['score']:.2f})"
    except Exception:
        return (f"{prefix}Could not generate an answer — no ANTHROPIC_API_KEY set "
                f"and the local QA model could not be loaded. Please configure an "
                f"API key or check your internet connection.")

import streamlit as st

st.set_page_config(page_title="News AI Analyzer", page_icon="📰", layout="wide")

st.sidebar.title("⚙️ Settings")
api_key = st.sidebar.text_input(
    "Anthropic API Key (for Q&A)", type="password",
    help="Optional. If left blank, the app falls back to a local extractive QA model."
)
summary_len = st.sidebar.slider("Summary length (max words)", 50, 300, 150, step=10)
top_k_keywords = st.sidebar.slider("Number of keywords", 5, 20, 10)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "**Pipeline:**\n"
    "1. Preprocessing (NLTK)\n"
    "2. Summarization (BART)\n"
    "3. Sentiment (DistilBERT)\n"
    "4. Keywords (RAKE)\n"
    "5. Entities (spaCy)\n"
    "6. Q&A (Claude / extractive fallback)"
)

st.title("📰 Intelligent News Summarization & Sentiment Analysis System")
st.caption("NLP + LLM powered article analysis: summarize, detect sentiment, extract entities, and ask questions.")

col_input, col_output = st.columns([1, 1.3])

with col_input:
    st.subheader("1. Input Article")
    input_mode = st.radio("Input method", ["Paste text", "Upload .txt file"], horizontal=True)

    article_text = ""
    if input_mode == "Paste text":
        article_text = st.text_area("Paste the news article here:", height=350,
                                     placeholder="Paste full article text...")
    else:
        uploaded = st.file_uploader("Upload a .txt file", type=["txt"])
        if uploaded:
            article_text = uploaded.read().decode("utf-8", errors="ignore")
            st.text_area("Preview:", article_text, height=300)

    analyze_clicked = st.button("🔍 Analyze Article", type="primary", use_container_width=True)

with col_output:
    st.subheader("2. Results")

    if analyze_clicked:
        if not article_text or len(article_text.strip()) < 50:
            st.warning("Please provide an article with at least a few sentences of text.")
        else:
            with st.spinner("Preprocessing text..."):
                pre = preprocess(article_text)
            st.session_state["article_text"] = article_text

            tabs = st.tabs(["📝 Summary", "😊 Sentiment", "🏷️ Keywords & Entities", "❓ Ask a Question"])

            with tabs[0]:
                with st.spinner("Generating summary..."):
                    summary = summarize_text(article_text, max_length=summary_len)
                st.session_state["summary"] = summary
                st.write(summary)
                orig_words = len(pre["cleaned_text"].split())
                summ_words = len(summary.split())
                reduction = 100 * (1 - summ_words / max(orig_words, 1))
                st.caption(f"Original: {orig_words} words → Summary: {summ_words} words "
                           f"({reduction:.0f}% reduction)")

            with tabs[1]:
                with st.spinner("Analyzing sentiment..."):
                    sentiment = analyze_sentiment(article_text)
                label = sentiment["label"]
                score = sentiment["score"]
                emoji = {"POSITIVE": "🟢", "NEGATIVE": "🔴", "NEUTRAL": "🟡"}.get(label, "🟡")
                st.metric("Overall Sentiment", f"{emoji} {label}", f"{score*100:.1f}% confidence")
                st.progress(min(max(score, 0.0), 1.0))

            with tabs[2]:
                with st.spinner("Extracting keywords..."):
                    keywords = extract_keywords(article_text, top_n=top_k_keywords)
                st.markdown("**Top Keywords / Phrases:**")
                st.write(", ".join(keywords) if keywords else "No keywords found.")

                with st.spinner("Extracting named entities..."):
                    entities = extract_entities(article_text)
                st.markdown("**Named Entities:**")
                if entities:
                    for ent_type, ent_list in entities.items():
                        st.markdown(f"- **{ent_type}**: {', '.join(ent_list[:15])}")
                else:
                    st.write("No entities found or spaCy model unavailable.")

            with tabs[3]:
                st.markdown("Ask a question about the article below (answered using prompt-engineered LLM Q&A, "
                             "grounded strictly in the article text).")

    if "article_text" in st.session_state:
        st.markdown("---")
        st.subheader("💬 Ask a Question About This Article")
        question = st.text_input("Your question:")
        if st.button("Get Answer"):
            if not question.strip():
                st.warning("Please type a question.")
            else:
                with st.spinner("Thinking..."):
                    answer = answer_question_llm(
                        st.session_state["article_text"], question, api_key=api_key or None
                    )
                st.info(answer)

st.markdown("---")
st.caption("Built for the Intelligent News Summarization and Sentiment Analysis System project · "
           "NLP pipeline: NLTK · Transformers (BART/DistilBERT) · spaCy · RAKE · Claude API")