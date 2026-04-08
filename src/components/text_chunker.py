"""
Text Chunking Module
Splits text into overlapping chunks for RAG
"""
from typing import List


class TextChunker:
    """Split text into overlapping chunks."""
    
    def __init__(self, chunk_size: int = 400, overlap: int = 100):
        """
        Initialize the chunker.
        
        Args:
            chunk_size: Target size of each chunk in words
            overlap: Number of overlapping words between chunks
        """
        self.chunk_size = chunk_size
        self.overlap = overlap
    
    def chunk_text(self, text: str) -> List[str]:
        """
        Split text into overlapping chunks.
        
        Args:
            text: Text to chunk
            
        Returns:
            List of text chunks
        """
        # Split by words
        words = text.split()
        
        if len(words) <= self.chunk_size:
            return [text]
        
        chunks = []
        step = self.chunk_size - self.overlap
        
        for i in range(0, len(words), step):
            chunk_words = words[i:i + self.chunk_size]
            chunk_text = " ".join(chunk_words)
            chunks.append(chunk_text)
            
            # Stop if we've reached the end
            if i + self.chunk_size >= len(words):
                break
        
        return chunks


def create_chunks(text: str, chunk_size: int = 400, overlap: int = 100) -> List[str]:
    """
    Convenience function to chunk text with default parameters.
    
    Args:
        text: Text to chunk
        chunk_size: Target size of each chunk in words
        overlap: Number of overlapping words between chunks
        
    Returns:
        List of text chunks
    """
    chunker = TextChunker(chunk_size=chunk_size, overlap=overlap)
    return chunker.chunk_text(text)
