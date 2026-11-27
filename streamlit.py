import streamlit as st

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface.embeddings import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFacePipeline
from transformers import pipeline

import tempfile
import os

# ---------------- STREAMLIT UI ----------------

st.set_page_config(
    page_title="PDF Question Answering",
    page_icon="📘",
    layout="wide"
)

st.title("📘 PDF Question Answering App")
st.write("Upload a PDF and ask questions from it.")

# ---------------- FILE UPLOAD ----------------

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)

# ---------------- PROCESS PDF ----------------

if uploaded_file is not None:

    # Save uploaded file temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(uploaded_file.read())
        pdf_path = tmp_file.name

    st.success("PDF Uploaded Successfully!")

    # Load PDF
    loader = PyPDFLoader(pdf_path)
    docs = loader.load()

    # Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(docs)

    # Create embeddings
    embedding = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Create vector store
    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embedding,
        persist_directory="my_db"
    )

    # Retriever
    retriever = vector_store.as_retriever(
        search_kwargs={"k": 3}
    )

    # ---------------- USER QUESTION ----------------

    query = st.text_input("Ask your question")

    if query:

        # Retrieve documents
        results = retriever.invoke(query)

        # Convert docs into context
        context = "\n\n".join(
            [doc.page_content for doc in results]
        )

        # Prompt Template
        prompt = PromptTemplate(
            template="""
You are a helpful assistant.

Answer ONLY using the given context.
If the answer is not in the context, say "I don't know".

Context:
{context}

Question:
{question}

Answer:
""",
            input_variables=["context", "question"]
        )

        # Final prompt
        final_prompt = prompt.invoke({
            "context": context,
            "question": query
        })

        # LLM Pipeline
        pipe = pipeline(
            "text-generation",
            model="gpt2",
            max_new_tokens=100
        )

        llm = HuggingFacePipeline(pipeline=pipe)

        # Generate answer
        with st.spinner("Generating Answer..."):
            result = llm.invoke(final_prompt)

        # Display answer
        st.subheader("Answer")
        st.write(result)

        # Optional: show retrieved chunks
        with st.expander("Retrieved Context"):
            st.write(context)

    # Delete temp file
    os.remove(pdf_path)