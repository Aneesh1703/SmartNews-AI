# Multi-Lingual News Explainer & Quiz Generator

This app uses a local LLaMA3 model + LangChain + RAG with the CNN/DailyMail dataset to:

- Summarize news articles
- Translate summaries to any language
- Explain complex terms for high school students
- Generate MCQ quizzes from the article
- Use RAG-based answering using a FAISS vector DB of news

## Features
- Input via PDF, URL, Text, or Topic
- Multilingual Translation
- RAG support using vectorized CNN/DailyMail dataset
- Simple UI with Streamlit

## Tech Stack
- LangChain
- Streamlit
- FAISS
- HuggingFace Embeddings (`all-MiniLM-L6-v2` or `bge-base-en-v1.5`)
- Local LLaMA3 backend (`ollama` or `open-webui` compatible)

## Setup Instructions

1. Clone this repo:
   ```bash
   git clone https://github.com/yourusername/news-explainer-ai.git
   cd news-explainer-ai
