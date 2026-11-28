
import os
import streamlit as st

from dotenv import load_dotenv
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI


# ==========================================
# Step 1: Load environment variables
# ==========================================

load_dotenv()

API_KEY = os.getenv("OPENROUTER_API_KEY")
MODEL_NAME = os.getenv("OPENROUTER_MODEL")


# ==========================================
# Step 2: Streamlit page configuration
# ==========================================

st.set_page_config(
    page_title="Medical RAG Chatbot",
    page_icon="🩺",
    layout="centered"
)

st.title("🩺 Medical RAG Chatbot")

st.write(
    "Ask questions about NEET, MCC Counselling "
    "and Medical Admissions."
)

st.divider()


# ==========================================
# Step 3: Check OpenRouter configuration
# ==========================================

if not API_KEY:

    st.error(
        "OpenRouter API key is missing. "
        "Please check your .env file."
    )

    st.stop()


if not MODEL_NAME:

    st.error(
        "OpenRouter model is missing. "
        "Please check OPENROUTER_MODEL in .env."
    )

    st.stop()


# ==========================================
# Step 4: Load HuggingFace embeddings
# ==========================================

@st.cache_resource
def load_embeddings():

    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )


# ==========================================
# Step 5: Load FAISS vector database
# ==========================================

@st.cache_resource
def load_database():

    embeddings = load_embeddings()

    return FAISS.load_local(
        "vectorstore",
        embeddings,
        allow_dangerous_deserialization=True
    )


try:

    vectorstore = load_database()

except Exception as e:

    st.error(
        "Unable to load FAISS vector database. "
        "Please run python ingest.py first."
    )

    st.exception(e)

    st.stop()


# ==========================================
# Step 6: Configure OpenRouter LLM
# ==========================================

llm = ChatOpenAI(
    model=MODEL_NAME,
    openai_api_key=API_KEY,
    openai_api_base="https://openrouter.ai/api/v1",
    temperature=0.1
)


# ==========================================
# Step 7: Initialize chat history
# ==========================================

if "messages" not in st.session_state:

    st.session_state.messages = []


# Display previous chat messages

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        # Display reference documents

        if message["role"] == "assistant":

            sources = message.get("sources", [])

            if sources:

                st.markdown("### 📚 Reference Documents")

                for index, source in enumerate(sources, start=1):

                    st.write(
                        f"{index}. 📄 {source['name']} "
                        f"| Page: {source['page']}"
                    )


# ==========================================
# Step 8: Question input
# ==========================================

st.subheader("Ask Your Question")

with st.form("question_form", clear_on_submit=True):

    question = st.text_input(
        "Enter your question:",
        placeholder="Example: What is NEET UG?"
    )

    submit_button = st.form_submit_button(
        "🔍 Ask Question",
        use_container_width=True
    )


# ==========================================
# Step 9: Retrieve relevant documents
# ==========================================

if submit_button and question.strip():

    # Save user question

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    try:

        with st.spinner("Searching your medical documents..."):

            # Retrieve top 4 relevant document chunks

            results = vectorstore.similarity_search(
                question,
                k=4
            )

            # Check retrieved documents

            if not results:

                answer = (
                    "Sorry, I could not find relevant "
                    "information in the uploaded documents."
                )

                sources = []

            else:

                # ==================================
                # Step 10: Prepare document context
                # ==================================

                context_parts = []

                sources = []

                for index, doc in enumerate(results, start=1):

                    source_name = doc.metadata.get(
                        "source",
                        "Unknown document"
                    )

                    page = doc.metadata.get("page")

                    if isinstance(page, int):

                        page_number = page + 1

                    else:

                        page_number = "Unknown"

                    # Add document content with source details

                    context_parts.append(
                        f"""
Source {index}:
Document: {source_name}
Page: {page_number}

Content:
{doc.page_content}
"""
                    )

                    # Avoid duplicate source entries

                    source_info = {
                        "name": source_name,
                        "page": page_number
                    }

                    if source_info not in sources:

                        sources.append(source_info)

                context = "\n\n".join(context_parts)


                # ==================================
                # Step 11: Create RAG prompt
                # ==================================

                prompt = f"""
You are an expert NEET and Medical Admission Assistant.

Your task is to answer questions using ONLY the
information available in the provided documents.

FOLLOW THESE RULES:

1. Give a clear and direct answer.
2. Explain the topic in simple language.
3. Use proper headings and bullet points.
4. Provide detailed explanations when the documents
   contain sufficient information.
5. Include important facts, dates, eligibility criteria,
   rules and procedures when available.
6. Never invent information or assume missing facts.
7. If information is not available, clearly say:
   "This information is not available in the uploaded documents."
8. Do not confuse NTA, NMC and MCC.
9. Do not provide medical diagnosis or treatment advice.
10. Use only the supplied document context as evidence.
11. If documents contain conflicting information,
    clearly mention the conflict instead of choosing
    an unsupported answer.

ANSWER FORMAT:

- Topic heading
- Introduction
- Detailed explanation
- Important points
- Conclusion (when appropriate)

DOCUMENT CONTEXT:

{context}

USER QUESTION:

{question}

Provide a detailed, accurate and well-structured answer.
"""


                # ==================================
                # Step 12: Generate answer
                # ==================================

                response = llm.invoke(prompt)

                answer = str(response.content)


        # ======================================
        # Step 13: Save assistant response
        # ======================================

        st.session_state.messages.append({

            "role": "assistant",

            "content": answer,

            "sources": sources

        })

        # Refresh the page to display chat history

        st.rerun()


    except Exception as e:

        st.error("Something went wrong while generating the answer.")

        st.exception(e)


elif submit_button:

    st.warning("Please enter a question first.")


# ==========================================
# Step 14: Clear chat history
# ==========================================

if st.session_state.messages:

    if st.button("🗑️ Clear Chat"):

        st.session_state.messages = []

        st.rerun()


# ==========================================
# Step 15: Medical information disclaimer
# ==========================================

st.divider()

st.caption(
    "Disclaimer: This chatbot provides information "
    "from uploaded documents for educational purposes. "
    "Always verify admission information with official "
    "authorities and consult qualified medical "
    "professionals for medical advice."
)
