from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from langchain_community.document_loaders import PyMuPDFLoader, WebBaseLoader
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langdetect import detect
import streamlit as st
import requests
import tempfile
import os


embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
vectorstore = FAISS.load_local("rag_index", embedding, allow_dangerous_deserialization=True)
retriever = vectorstore.as_retriever()

def local_llama3(prompt: str) -> str:
    headers = {"Content-Type": "application/json"}
    payload = {
        "model": "llama3",
        "prompt": prompt,
        "stream": False
    }
    try:
        response = requests.post(
            "http://localhost:11434/api/generate",
            headers=headers,
            json=payload,
            timeout=30
        )
        response.raise_for_status()
        return response.json()['response']
    except requests.exceptions.Timeout as e:
        logging.error(f"Request to LLaMA server timed out: {e}")
        raise ValueError("LLaMA server request timed out") from e
    except requests.exceptions.RequestException as e:
        logging.error(f"Request to LLaMA server failed: {e}")
        raise ValueError(f"Failed to connect to LLaMA server: {e}") from e
    except requests.exceptions.JSONDecodeError as e:
        logging.error(f"Invalid JSON response from LLaMA server: {response.text}")
        raise ValueError(f"Invalid JSON response from LLaMA server: {response.text}") from e

def wrap_prompt_input(x, **kwargs):
    if isinstance(x, dict):
        return local_llama3(x.get("text", x.get("topic", "")))
    return local_llama3(str(x))


llm = RunnableLambda(wrap_prompt_input)

summary_template = PromptTemplate.from_template("""
You are an expert news editor. Read the following news article and summarize it in **simple, neutral, and factual language**. 
Focus on the key events, people, and outcomes. Keep it concise, under 150 words.

---
{text}
""")

translate_template = PromptTemplate.from_template("""
Translate the following news summary into **{language}**, ensuring that the translation is clear, accurate, and formatted 
in **reader-friendly paragraphs**. Avoid overly formal or robotic tones.

---
{text}
""")

explanation_template = PromptTemplate.from_template("""
You're a teacher helping high school students understand a news article. 
Break down the following summary and explain any **complex terms, historical references, political events, or jargon** in **simple, clear language**.

Make your explanation informative and conversational.

---
{text}
""")

quiz_template = PromptTemplate.from_template("""
You are a teacher creating a quiz for students based on a news article. Using the following summary,
 generate **5 well-formed multiple choice questions**, each with 4 options and the correct answer clearly marked.

Follow this format:
Q1: ...
A. ...
B. ...
C. ...
D. ...
Answer: X

---
{text}
""")

article_gen_template = PromptTemplate.from_template("""
You are a professional journalist writing for a global news outlet. Write a **realistic, detailed, and factual news article**
(400–600 words) on the topic below. Use a standard news format: a compelling lead, clear structure, quotes (if relevant), 
and a neutral tone.

Be sure to answer:
- What happened?
- Who was involved?
- When and where did it happen?
- Why is it important?

Topic:
---
{topic}
""")

parser = StrOutputParser()

summary_chain = summary_template | llm | parser
translate_chain = translate_template | llm | parser
explanation_chain = explanation_template | llm | parser
quiz_chain = quiz_template | llm | parser
article_gen_chain = article_gen_template | llm | parser

rag_chain = RetrievalQA.from_chain_type(
    llm=llm,
    retriever=retriever,
    return_source_documents=True
)

st.title("Multi-Lingual News Explainer & Quiz Generator")

source = st.radio("Choose input method:", ["Paste Text", "Upload PDF", "Enter URL", "Generate from Topic"])
news_article = ""
topic = ""

if source == "Paste Text":
    news_article = st.text_area("Paste the news article or paragraph:", height=200)

elif source == "Upload PDF":
    pdf = st.file_uploader("Upload a news article PDF")
    if pdf:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
            tmp_file.write(pdf.read())
            tmp_file.flush()
            loader = PyMuPDFLoader(tmp_file.name)
            docs = loader.load()
            news_article = "\n".join([doc.page_content for doc in docs])
        os.unlink(tmp_file.name)

elif source == "Enter URL":
    url = st.text_input("Enter news article URL")
    if url:
        try:
            loader = WebBaseLoader(url)
            docs = loader.load()
            news_article = "\n".join([doc.page_content for doc in docs])
        except Exception as e:
            st.error(f"Failed to load URL: {e}")

elif source == "Generate from Topic":
    topic = st.text_input("Enter a topic to generate a news article (e.g., Climate Change, AI in Healthcare):")
    if topic:
        with st.spinner("Generating article from topic..."):
            news_article = article_gen_chain.invoke({"topic": topic})
            st.subheader("Generated Article")
            st.write(news_article)

language = st.text_input("Enter target language for translation (or leave blank for none):")

mode = st.selectbox("Choose method:", ["Summarize My Input", "RAG from CNN Dataset"])

if mode == "Summarize My Input" and st.button("Generate Summary, Explanation & Quiz") and news_article.strip():
    try:
        detected_lang = detect(news_article)
        st.markdown(f"Detected Input Language: `{detected_lang}`")

        with st.spinner("Summarizing article..."):
            summary = summary_chain.invoke({"text": news_article})
            st.subheader("Summary")
            st.write(summary)

        if language.strip():
            with st.spinner(f"Translating summary to {language}..."):
                translated = translate_chain.invoke({"text": summary, "language": language})
                st.subheader(f"Translated Summary in {language}")
                st.markdown(translated.replace('\n', '\n\n'))

        with st.spinner("Explaining complex terms..."):
            explanation = explanation_chain.invoke({"text": summary})
            st.subheader("Simple Explanation")
            st.write(explanation)

        with st.spinner("Generating quiz..."):
            quiz = quiz_chain.invoke({"text": summary})
            st.subheader("Quiz Based on Article")
            st.write(quiz)
            st.download_button("Download Quiz", quiz, file_name="quiz.txt")

    except Exception as e:
        st.error(f"An error occurred: {e}")

elif mode == "RAG from CNN Dataset" and st.button("Use RAG-Based Answering") and news_article.strip():
    try:
        query = news_article.strip()
        if not query.endswith("?"):
            query = f"What is the news about: {query}?"

        with st.spinner("Searching relevant articles..."):
            rag_result = rag_chain.invoke({"query": query})
            st.subheader("RAG-Based Answer")
            st.write(rag_result["result"])

            with st.expander("Sources from CNN Dataset"):
                for doc in rag_result["source_documents"]:
                    st.markdown(f"{doc.page_content[:500]}...")

    except Exception as e:
        st.error(f"RAG failed: {e}")
else:
    st.info("Provide input and click the button to get started.")

class NewsInputValidator:
    """Validator for news article URLs and text inputs."""

    @staticmethod
    def validate_url(url: str) -> bool:
        """Validate that a URL is well-formed and uses http/https protocol."""
        if not url or not isinstance(url, str):
            return False
        try:
            parsed = requests.utils.urlparse(url)
            return parsed.scheme in ("http", "https") and bool(parsed.netloc)
        except (ValueError, AttributeError):
            return False

    @staticmethod
    def validate_text(text: str, min_length: int = 50) -> bool:
        """Validate that text input is non-empty and meets minimum length."""
        if not text or not isinstance(text, str):
            return False
        return len(text.strip()) >= min_length

    @staticmethod
    def validate_topic(topic: str) -> bool:
        """Validate that a topic is non-empty and reasonable length."""
        if not topic or not isinstance(topic, str):
            return False
        return 2 <= len(topic.strip()) <= 200

import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)
