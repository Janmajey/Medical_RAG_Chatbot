# 🩺 Medical RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot that answers questions about **NEET UG, MCC Counselling and Medical Admissions** using official PDF documents as its knowledge base.

Answers are grounded only in the uploaded documents, and every answer shows the source document and page number it came from.

## Tech Stack

- **Streamlit** – chat UI
- **LangChain** – document loading, chunking and retrieval
- **HuggingFace Sentence Transformers** (`all-MiniLM-L6-v2`) – embeddings
- **FAISS** – vector database
- **OpenRouter** (via `langchain-openai`) – LLM for answer generation

## How It Works

1. `ingest.py` loads every PDF in `documents/`, splits it into 1000-character chunks (200 overlap), embeds them and saves a FAISS index to `vectorstore/`.
2. `app.py` takes a question, retrieves the top 4 most relevant chunks from FAISS, and sends them with a strict prompt to the LLM.
3. The answer is displayed with its reference documents and page numbers.

## Project Structure

```
Medical_RAG_Chatbot/
├── app.py              # Streamlit chatbot app
├── ingest.py           # Builds the FAISS vector database from PDFs
├── requirements.txt
├── .env.example        # Template for environment variables
├── documents/          # Source PDFs (NEET, MCC, NMC, Gujarat admission)
└── vectorstore/        # Pre-built FAISS index
```

## Setup

```bash
git clone https://github.com/Janmajey/Medical_RAG_Chatbot.git
cd Medical_RAG_Chatbot

python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

pip install -r requirements.txt
```

Create a `.env` file (copy `.env.example`) and add your OpenRouter details:

```
OPENROUTER_API_KEY=your_openrouter_api_key_here
OPENROUTER_MODEL=your_model_name_here
```

## Run

```bash
# Only needed if you add or change PDFs in documents/
python ingest.py

# Start the chatbot
streamlit run app.py
```

## Disclaimer

This chatbot provides information from the uploaded documents for educational purposes only. Always verify admission information with official authorities.
