"""
RAG Pipeline Module
Orchestrates the complete RAG workflow
"""
from typing import List, Tuple, Optional
import os
from components.pdf_extractor import extract_text_from_pdf, clean_text
from components.text_chunker import create_chunks
from components.embeddings import embed_chunks
from components.vector_store import create_vector_store, VectorStore
from components.llm_interface import LLMInterface


class RAGPipeline:
    """Complete RAG pipeline for document Q&A."""
    
    def __init__(
        self,
        chunk_size: int = 400,
        overlap: int = 100,
        embedding_model: str = "all-MiniLM-L6-v2",
        llm_model: str = "gpt-3.5-turbo",
        api_key: Optional[str] = None
    ):
        """
        Initialize the RAG pipeline.
        
        Args:
            chunk_size: Target size of each chunk in words
            overlap: Number of overlapping words between chunks
            embedding_model: Name of the Sentence Transformer model
            llm_model: Name of the LLM model to use
            api_key: OpenAI API key
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.embedding_model = embedding_model
        self.llm_model = llm_model
        self.api_key = api_key
        
        self.chunks: List[str] = []
        self.vector_store: Optional[VectorStore] = None
        self.llm: Optional[LLMInterface] = None
        self.document_name: str = ""
    
    def load_document(self, pdf_path: str) -> Tuple[int, int]:
        """
        Load and process a PDF document.
        
        Args:
            pdf_path: Path to the PDF file
            
        Returns:
            Tuple of (num_chunks, num_embeddings)
        """
        # Extract text from PDF
        text, _ = extract_text_from_pdf(pdf_path)
        text = clean_text(text)
        
        # Create chunks
        self.chunks = create_chunks(text, chunk_size=self.chunk_size, overlap=self.overlap)
        
        # Generate embeddings
        embeddings, _ = embed_chunks(self.chunks, model_name=self.embedding_model)
        
        # Create vector store
        self.vector_store = create_vector_store(embeddings, self.chunks)
        
        # Initialize LLM interface
        self.llm = LLMInterface(api_key=self.api_key, model=self.llm_model)
        
        # Store document name
        self.document_name = os.path.basename(pdf_path)
        
        return len(self.chunks), len(embeddings)
    
    def answer_question(self, question: str, k: int = 3) -> Tuple[str, List[str]]:
        """
        Answer a question about the loaded document.
        
        Args:
            question: User's question
            k: Number of chunks to retrieve
            
        Returns:
            Tuple of (answer, retrieved_chunks)
        """
        if self.vector_store is None or self.llm is None:
            raise ValueError("No document loaded. Call load_document() first.")
        
        # Generate embedding for the question
        from components.embeddings import EmbeddingGenerator
        generator = EmbeddingGenerator(model_name=self.embedding_model)
        question_embedding = generator.embed_text(question)
        
        # Retrieve relevant chunks
        retrieved_chunks, _ = self.vector_store.search(question_embedding, k=k)
        
        # Generate answer using LLM
        answer = self.llm.generate_answer(question, retrieved_chunks)
        
        return answer, retrieved_chunks
    
    def reset(self):
        """Reset the pipeline state."""
        self.chunks = []
        self.vector_store = None
        self.llm = None
        self.document_name = ""
