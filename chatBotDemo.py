import streamlit as st
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# Function to load and prepare the vectorstore
def load_vectorstore():
    # Load your text documents (replace 'cpp_notes.txt' with your file)
    loader = TextLoader("C++_Introduction.txt")
    documents = loader.load()

    # Split documents into chunks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    final_documents = text_splitter.split_documents(documents)

    # Initialize embeddings
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

    # Create FAISS vectorstore
    db = FAISS.from_documents(final_documents, embeddings)
    return db

# Load vectorstore once
db = load_vectorstore()

# Streamlit UI
st.title("C++ Question Answering App")

query = st.text_input("Enter your question about C++")

if query:
    docs = db.similarity_search(query, k=3)
    st.subheader("Retrieved Context")
    for i, doc in enumerate(docs):
        st.write(f"**Result {i+1}:**")
        st.write(doc.page_content)
