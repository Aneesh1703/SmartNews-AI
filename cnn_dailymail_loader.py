import pandas as pd
from langchain_core.documents import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from analytics import log_execution


@log_execution
def load_and_index_dataset():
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