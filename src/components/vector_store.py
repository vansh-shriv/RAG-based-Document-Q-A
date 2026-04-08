"""
Vector Store Module
Store and retrieve embeddings using FAISS
"""
from typing import List, Tuple
import numpy as np
import faiss


class VectorStore:
    """Simple vector store using FAISS."""
    
    def __init__(self, embeddings: np.ndarray, chunks: List[str]):
        """
        Initialize the vector store.
        
        Args:
            embeddings: Numpy array of embeddings (shape: [n_chunks, embedding_dim])
            chunks: List of text chunks corresponding to embeddings
        """
        self.chunks = chunks
        self.embeddings = embeddings.astype(np.float32)
        
        # Create FAISS index
        embedding_dim = embeddings.shape[1]
        self.index = faiss.IndexFlatL2(embedding_dim)
        self.index.add(self.embeddings)
    
    def search(self, query_embedding: np.ndarray, k: int = 3) -> Tuple[List[str], List[float]]:
        """
        Search for the k most similar chunks to a query embedding.
        
        Args:
            query_embedding: Query embedding (shape: [1, embedding_dim])
            k: Number of chunks to retrieve
            
        Returns:
            Tuple of (retrieved_chunks, distances)
        """
        # Ensure query_embedding is float32 and has correct shape
        query_embedding = query_embedding.astype(np.float32)
        if len(query_embedding.shape) == 1:
            query_embedding = query_embedding.reshape(1, -1)
        
        distances, indices = self.index.search(query_embedding, k)
        
        retrieved_chunks = [self.chunks[i] for i in indices[0]]
        distances = distances[0].tolist()
        
        return retrieved_chunks, distances
    
    def get_all_chunks(self) -> List[str]:
        """Get all stored chunks."""
        return self.chunks
    
    def get_num_chunks(self) -> int:
        """Get the number of stored chunks."""
        return len(self.chunks)


def create_vector_store(embeddings: np.ndarray, chunks: List[str]) -> VectorStore:
    """
    Convenience function to create a vector store.
    
    Args:
        embeddings: Numpy array of embeddings
        chunks: List of text chunks
        
    Returns:
        VectorStore instance
    """
    return VectorStore(embeddings, chunks)
