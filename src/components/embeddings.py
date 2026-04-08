"""
Embeddings Module
Generates embeddings for text chunks using Sentence Transformers
"""
from typing import List, Union
import numpy as np
from sentence_transformers import SentenceTransformer


class EmbeddingGenerator:
    """Generate embeddings for text using Sentence Transformers."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding generator.
        
        Args:
            model_name: Name of the Sentence Transformer model to use
        """
        self.model = SentenceTransformer(model_name)
        self.model_name = model_name
    
    def embed_text(self, text: Union[str, List[str]]) -> np.ndarray:
        """
        Generate embeddings for text.
        
        Args:
            text: Text or list of texts to embed
            
        Returns:
            Numpy array of embeddings (shape: [n_texts, embedding_dim])
        """
        if isinstance(text, str):
            text = [text]
        
        embeddings = self.model.encode(text, convert_to_numpy=True)
        return embeddings
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of the embeddings."""
        return self.model.get_sentence_embedding_dimension()


def embed_chunks(chunks: List[str], model_name: str = "all-MiniLM-L6-v2") -> tuple:
    """
    Convenience function to embed text chunks.
    
    Args:
        chunks: List of text chunks to embed
        model_name: Name of the Sentence Transformer model to use
        
    Returns:
        Tuple of (embeddings, embedding_generator)
    """
    generator = EmbeddingGenerator(model_name=model_name)
    embeddings = generator.embed_text(chunks)
    return embeddings, generator
