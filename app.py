import streamlit as st
import tempfile
import os
import sys

from langchain_community.llms import Ollama
from langchain_community.document_loaders import PyPDFLoader
from langchain.prompts import PromptTemplate
from langchain_community.vectorstores import DocArrayInMemorySearch
from langchain_community.embeddings import OllamaEmbeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from ollama import Client

# Set up the Streamlit page configuration
st.set_page_config(page_title="PDF Chat with Ollama", layout="wide")

# --- Streamlit UI ---
st.title("📄 Chat with Your PDF")
st.markdown("Upload a PDF file and start a conversation with your document using an Ollama LLM.")

# --- Ollama Model Selection ---
@st.cache_data
def get_ollama_models():
    import json, urllib.request
    host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
    url = f"{host.rstrip('/')}/api/tags"
    try:
        with urllib.request.urlopen(url, timeout=5) as resp:
            data = json.load(resp)
        items = data.get("models", [])
        names = []
        for m in items:
            if isinstance(m, dict):
                names.append(m.get("name") or m.get("model") or m.get("tag"))
            elif isinstance(m, str):
                names.append(m)
        return [n for n in names if n]
    except Exception as e:
        st.error(f"Could not connect to Ollama. Please ensure Ollama is running and a model is downloaded: {e}")
        return []

available_models = get_ollama_models()
st.caption(f"Found {len(available_models)} Ollama models from {os.getenv('OLLAMA_HOST', 'http://localhost:11434')}")
if not available_models:
    st.warning("No Ollama models found. Ensure the Ollama daemon is running and at least one model is pulled.")
    st.stop()

# Dropdown for selecting the main LLM
preferred_llm = next((i for i, n in enumerate(available_models) if "llama3.2:1b" in n or "llama3" in n), 0)
llm_model = st.selectbox("Select the main LLM model:", options=available_models, index=preferred_llm)

# Dropdown for selecting the embeddings model
preferred_embed = next((i for i, n in enumerate(available_models) if "mxbai-embed-large" in n or "bge" in n), 0)
embeddings_model = st.selectbox("Select the embeddings model:", options=available_models, index=preferred_embed)

# File uploader widget
uploaded_file = st.file_uploader("Upload a PDF file", type="pdf")

# --- Core LangChain Logic (Cached) ---
@st.cache_resource
def get_chain(pdf_file, llm_model_name, embeddings_model_name):
    """
    Creates and returns the LangChain document processing chain.
    This function is cached to prevent re-running on every interaction
    as long as the inputs (file, model names) are the same.
    """
    if not pdf_file:
        return None

    # Save the uploaded file to a temporary file to be processed by PyPDFLoader
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(pdf_file.read())
        temp_file_path = temp_file.name

    try:
        # 1. Create the LLM and Embeddings models using the selected models
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        st.write(f"Initializing models: LLM='{llm_model_name}', Embeddings='{embeddings_model_name}' on {host}...")
        llm = Ollama(model=llm_model_name, base_url=host)
        embeddings = OllamaEmbeddings(model=embeddings_model_name, base_url=host)

        # 2. Load the PDF file and create a retriever for context
        st.write("Loading and processing PDF...")
        loader = PyPDFLoader(temp_file_path)
        pages = loader.load_and_split()
        store = DocArrayInMemorySearch.from_documents(pages, embedding=embeddings)
        retriever = store.as_retriever()

        # 3. Define the prompt template
        template = """
        Answer the question based only on the context provided.

        Context: {context}

        Question: {question}
        """
        prompt = PromptTemplate.from_template(template)

        def format_docs(docs):
            return "\n\n".join(doc.page_content for doc in docs)

        # 4. Build the chain of operations
        st.write("Building conversational chain...")
        chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        return chain
    except Exception as e:
        st.error(f"An error occurred while processing the PDF: {e}")
        return None
    finally:
        # Clean up the temporary file
        if os.path.exists(temp_file_path):
            os.remove(temp_file_path)

# Initialize chat history in session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# --- Main App Logic ---
if uploaded_file:
    chain = get_chain(uploaded_file, llm_model, embeddings_model)
    if chain:
        # Display existing chat messages from history
        for message in st.session_state.messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])

        # Chat input for user questions
        if prompt := st.chat_input("Ask a question about the document..."):
            # Display user message in chat message container
            with st.chat_message("user"):
                st.markdown(prompt)
            # Add user message to chat history
            st.session_state.messages.append({"role": "user", "content": prompt})

            # Get AI response
            with st.spinner("Thinking..."):
                response = chain.invoke({"question": prompt})
                # Display assistant response in chat message container
                with st.chat_message("assistant"):
                    st.markdown(response)
                # Add assistant response to chat history
                st.session_state.messages.append({"role": "assistant", "content": response})

else:
    st.info("Please upload a PDF file to begin.")
