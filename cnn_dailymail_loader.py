import os
import sys
import pandas as pd
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Define dataset path with validation
DATASET_PATH = "C:\\Users\\ANEESH\\Music\\Aneesh Data (2)\\Aneesh Projects\\cnn_dailymail\\train.csv"

def validate_dataset_path(path: str) -> None:
    """Validate that the dataset file exists and is readable."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not os.path.isfile(path):
        raise ValueError(f"Dataset path is not a file: {path}")
    if not os.access(path, os.R_OK):
        raise PermissionError(f"Dataset file is not readable: {path}")

def load_dataset(path: str) -> pd.DataFrame:
    """Load and validate the CNN DailyMail dataset."""
    try:
        validate_dataset_path(path)
        df = pd.read_csv(path)
        if df.empty:
            raise ValueError("Dataset is empty")
        if "article" not in df.columns:
            raise ValueError("Dataset missing required 'article' column")
        return df
    except FileNotFoundError as e:
        print(f"ERROR: {e}")
        print("Please ensure the dataset file exists at the specified path.")
        sys.exit(1)
    except PermissionError as e:
        print(f"ERROR: {e}")
        print("Please check file permissions for the dataset.")
        sys.exit(1)
    except pd.errors.EmptyDataError:
        print("ERROR: Dataset file is empty or corrupted.")
        sys.exit(1)
    except Exception as e:
        print(f"ERROR loading dataset: {e}")
        sys.exit(1)

def main() -> None:
    """Main function to build and save the FAISS index."""
    try:
        # Load and validate dataset
        df = load_dataset(DATASET_PATH)

        # Drop rows with missing articles
        df = df.dropna(subset=["article"])
        if df.empty:
            raise ValueError("No valid articles after dropping missing values")

        # Sample data
        df = df.sample(n=min(5000, len(df)), random_state=42)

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

    except Exception as e:
        print(f"ERROR building vector store: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
