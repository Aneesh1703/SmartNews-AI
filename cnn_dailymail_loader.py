import pandas as pd
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Load the CSV file
df = pd.read_csv("C:\\Users\\ANEESH\\Music\\Aneesh Data (2)\\Aneesh Projects\\cnn_dailymail\\train.csv") 

# Drop rows with missing articles
df = df.dropna(subset=["article"])
df = df.sample(n=5000, random_state=42)

batch_size = 5000
for i in range(0, len(df), batch_size):
    batch = df.iloc[i:i+batch_size]

# Convert to LangChain Documents
docs = []
for _, row in df.iterrows():
    article = str(row["article"])
    summary = str(row["highlights"]) if "highlights" in row else ""
    docs.append(Document(page_content=article, metadata={"summary": summary}))

print(f"Loaded {len(docs)} articles from CSV")

# Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# Use sentence-transformer for embeddings
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Build FAISS vector DB
vectorstore = FAISS.from_documents(chunks, embedding)

# Save index
vectorstore.save_local("rag_index")

print("Vector DB saved to ./rag_index")

import os
import sys
import pandas as pd
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

def validate_dataset_path(dataset_path: str) -> None:
    """Validate that the dataset path exists and is a file."""
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(
            f"Dataset file not found at: {dataset_path}\n"
            "Please ensure the CNN DailyMail dataset CSV file exists at the specified path."
        )
    if not os.path.isfile(dataset_path):
        raise ValueError(
            f"Path is not a file: {dataset_path}\n"
            "Please provide a valid CSV file path."
        )

def validate_csv_schema(df: pd.DataFrame) -> None:
    """Validate that the CSV has the required columns for CNN DailyMail dataset."""
    required_columns = ["article", "highlights"]
    missing_columns = [col for col in required_columns if col not in df.columns]
    if missing_columns:
        raise ValueError(
            f"CSV file is missing required columns: {', '.join(missing_columns)}\n"
            f"Expected columns: {', '.join(required_columns)}\n"
            "Please ensure the CSV follows the CNN DailyMail dataset format."
        )
    if df.empty:
        raise ValueError("CSV file is empty. Please provide a non-empty dataset.")

# Load the CSV file with validation
dataset_path = "C:\\Users\\ANEESH\\Music\\Aneesh Data (2)\\Aneesh Projects\\cnn_dailymail\\train.csv"
try:
    validate_dataset_path(dataset_path)
    df = pd.read_csv(dataset_path)
    validate_csv_schema(df)
except (FileNotFoundError, ValueError) as e:
    print(f"Error loading dataset: {e}")
    sys.exit(1)

# Drop rows with missing articles
df = df.dropna(subset=["article"])
df = df.sample(n=5000, random_state=42)

batch_size = 5000
for i in range(0, len(df), batch_size):
    batch = df.iloc[i:i+batch_size]

# Convert to LangChain Documents
docs = []
for _, row in df.iterrows():
    article = str(row["article"])
    summary = str(row["highlights"]) if "highlights" in row else ""
    docs.append(Document(page_content=article, metadata={"summary": summary}))

print(f"Loaded {len(docs)} articles from CSV")

# Split into chunks
splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
chunks = splitter.split_documents(docs)

# Use sentence-transformer for embeddings
embedding = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

# Build FAISS vector DB
vectorstore = FAISS.from_documents(chunks, embedding)

# Save index
vectorstore.save_local("rag_index")

print("Vector DB saved to ./rag_index")
