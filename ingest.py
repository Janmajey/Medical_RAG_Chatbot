
import os
from pathlib import Path

# Reads PDF pages
from langchain_community.document_loaders import PyPDFLoader
# Breaks long text into chunks
from langchain_text_splitters import RecursiveCharacterTextSplitter
# Converts chunks into numerical vectors
from langchain_huggingface import HuggingFaceEmbeddings
# Stores and searches vectors
from langchain_community.vectorstores import FAISS

DOCUMENTS_FOLDER = "documents"
VECTORSTORE_FOLDER = "vectorstore"

# Step 1: Load PDF documents
all_documents = []

for pdf_file in Path(DOCUMENTS_FOLDER).glob("*.pdf"):
    print(f"Loading: {pdf_file.name}")

    loader = PyPDFLoader(str(pdf_file))
    pages = loader.load()

    for page in pages:
        page.metadata["source"] = pdf_file.name

    all_documents.extend(pages)

if not all_documents:
    raise ValueError("No PDF documents found!")

print("Total pages:", len(all_documents))

# Step 2: Split documents into chunks
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)

chunks = text_splitter.split_documents(all_documents)

print("Total chunks:", len(chunks))

# Step 3: Create embeddings
embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# Step 4: Create FAISS vector database
vectorstore = FAISS.from_documents(
    chunks,
    embeddings
)

# Step 5: Save vector database
vectorstore.save_local(VECTORSTORE_FOLDER)
print("FAISS database created successfully!")
