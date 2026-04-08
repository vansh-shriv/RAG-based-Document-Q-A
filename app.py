"""
Streamlit UI for RAG-based Document Q&A
Run with: streamlit run app.py
"""
import streamlit as st
import sys
import os
from pathlib import Path

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import RAGPipeline

# Configure Streamlit page
st.set_page_config(
    page_title="RAG Document Q&A",
    page_icon="📄",
    layout="wide"
)

st.title("📄 RAG-Based Document Q&A")
st.markdown("Upload a PDF and ask questions about its content")

# Initialize session state
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "document_name" not in st.session_state:
    st.session_state.document_name = ""
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Sidebar for document upload
with st.sidebar:
    st.header("📄 Upload Document")
    
    uploaded_file = st.file_uploader("Choose a PDF file", type="pdf")
    
    if uploaded_file is not None:
        # Save uploaded file
        os.makedirs("uploads", exist_ok=True)
        file_path = os.path.join("uploads", uploaded_file.name)
        
        with open(file_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Process document
        with st.spinner("Processing document..."):
            try:
                st.session_state.pipeline = RAGPipeline()
                num_chunks, num_embeddings = st.session_state.pipeline.load_document(file_path)
                st.session_state.document_name = uploaded_file.name
                st.session_state.chat_history = []
                
                st.success(f"✅ Document loaded successfully!")
                st.info(f"📊 Statistics:\n- Chunks: {num_chunks}\n- Embeddings: {num_embeddings}")
            
            except Exception as e:
                st.error(f"❌ Error processing document: {str(e)}")
    
    # Display current document
    if st.session_state.document_name:
        st.divider()
        st.markdown("### Current Document")
        st.write(st.session_state.document_name)
        
        if st.button("Clear Document"):
            st.session_state.pipeline = None
            st.session_state.document_name = ""
            st.session_state.chat_history = []
            st.rerun()

# Main content area
if st.session_state.pipeline is None:
    st.info("👈 Please upload a PDF document first")
else:
    # Create two columns for better layout
    col1, col2 = st.columns([1, 1])
    
    # Chat interface
    st.markdown("### 💬 Ask Questions")
    
    # Display chat history
    for i, msg in enumerate(st.session_state.chat_history):
        if msg["role"] == "user":
            st.write(f"**You:** {msg['content']}")
        else:
            st.write(f"**Assistant:** {msg['content']}")
            if msg.get("sources"):
                with st.expander("📖 Retrieved Chunks"):
                    for j, source in enumerate(msg["sources"], 1):
                        st.markdown(f"**Chunk {j}:**\n{source}")
    
    # Question input
    question = st.text_input("Enter your question:", key="question_input")
    
    if st.button("Ask", type="primary"):
        if question.strip():
            with st.spinner("Retrieving relevant chunks and generating answer..."):
                try:
                    answer, retrieved_chunks = st.session_state.pipeline.answer_question(question, k=3)
                    
                    # Add to chat history
                    st.session_state.chat_history.append({
                        "role": "user",
                        "content": question
                    })
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": retrieved_chunks
                    })
                    
                    st.rerun()
                
                except Exception as e:
                    st.error(f"❌ Error generating answer: {str(e)}")
        else:
            st.warning("Please enter a question")

# Footer
st.divider()
st.markdown(
    """
    <div style='text-align: center; color: gray; font-size: 0.9em;'>
    RAG-based Document Q&A MVP | Built with Streamlit, Sentence Transformers & OpenAI
    </div>
    """,
    unsafe_allow_html=True
)
