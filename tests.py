"""
Unit tests for RAG Pipeline components
Run with: pytest test_pipeline.py -v
"""
import sys
from pathlib import Path
import tempfile
from io import BytesIO

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from components.text_chunker import TextChunker, create_chunks
from components.embeddings import EmbeddingGenerator, embed_chunks
from components.vector_store import VectorStore
import numpy as np


def test_text_chunker_basic():
    """Test basic text chunking functionality."""
    text = " ".join(["word"] * 1000)  # 1000 words
    chunker = TextChunker(chunk_size=100, overlap=10)
    chunks = chunker.chunk_text(text)
    
    assert len(chunks) > 0, "Should create chunks"
    assert all(isinstance(c, str) for c in chunks), "All chunks should be strings"
    print("✅ test_text_chunker_basic passed")


def test_text_chunker_small_text():
    """Test chunker with text smaller than chunk size."""
    text = "This is a small text."
    chunker = TextChunker(chunk_size=100, overlap=10)
    chunks = chunker.chunk_text(text)
    
    assert len(chunks) == 1, "Should return single chunk for small text"
    assert chunks[0] == text, "Chunk should match original text"
    print("✅ test_text_chunker_small_text passed")


def test_create_chunks_function():
    """Test convenience function for chunking."""
    text = " ".join(["word"] * 500)
    chunks = create_chunks(text, chunk_size=100, overlap=20)
    
    assert len(chunks) > 0, "Should create chunks"
    assert isinstance(chunks, list), "Should return list"
    print("✅ test_create_chunks_function passed")


def test_embedding_generator_single():
    """Test embedding single text."""
    generator = EmbeddingGenerator()
    text = "This is a test sentence."
    
    embeddings = generator.embed_text(text)
    
    assert embeddings.ndim == 2, "Should return 2D array"
    assert embeddings.shape[0] == 1, "Should have 1 embedding"
    assert embeddings.shape[1] > 0, "Embedding should have dimensions"
    print(f"✅ test_embedding_generator_single passed (dim: {embeddings.shape[1]})")


def test_embedding_generator_batch():
    """Test embedding multiple texts."""
    generator = EmbeddingGenerator()
    texts = ["First text.", "Second text.", "Third text."]
    
    embeddings = generator.embed_text(texts)
    
    assert embeddings.ndim == 2, "Should return 2D array"
    assert embeddings.shape[0] == 3, "Should have 3 embeddings"
    assert embeddings.shape[1] > 0, "Embedding should have dimensions"
    print(f"✅ test_embedding_generator_batch passed (3 embeddings, dim: {embeddings.shape[1]})")


def test_embedding_dimension():
    """Test getting embedding dimension."""
    generator = EmbeddingGenerator()
    dim = generator.get_embedding_dimension()
    
    assert isinstance(dim, int), "Dimension should be integer"
    assert dim > 0, "Dimension should be positive"
    print(f"✅ test_embedding_dimension passed (dim: {dim})")


def test_vector_store_basic():
    """Test vector store functionality."""
    # Create sample embeddings
    np.random.seed(42)
    embeddings = np.random.rand(10, 384).astype(np.float32)
    chunks = [f"Chunk {i}" for i in range(10)]
    
    store = VectorStore(embeddings, chunks)
    
    assert store.get_num_chunks() == 10, "Should have 10 chunks"
    assert len(store.get_all_chunks()) == 10, "Should retrieve all chunks"
    print("✅ test_vector_store_basic passed")


def test_vector_store_search():
    """Test vector store search functionality."""
    # Create sample embeddings - identical for chunks
    np.random.seed(42)
    embeddings = np.random.rand(10, 384).astype(np.float32)
    chunks = [f"Chunk {i}" for i in range(10)]
    
    store = VectorStore(embeddings, chunks)
    
    # Search with first embedding
    query = embeddings[0:1]
    results, distances = store.search(query, k=3)
    
    assert len(results) == 3, "Should return k results"
    assert all(isinstance(r, str) for r in results), "Results should be strings"
    assert len(distances) == 3, "Should have distances for results"
    print("✅ test_vector_store_search passed")


def test_vector_store_k_parameter():
    """Test vector store with different k values."""
    np.random.seed(42)
    embeddings = np.random.rand(10, 384).astype(np.float32)
    chunks = [f"Chunk {i}" for i in range(10)]
    
    store = VectorStore(embeddings, chunks)
    
    # Test different k values
    for k in [1, 3, 5, 10]:
        results, distances = store.search(embeddings[0:1], k=k)
        assert len(results) == k, f"Should return {k} results"
    
    print("✅ test_vector_store_k_parameter passed")


def test_end_to_end_pipeline():
    """Test end-to-end pipeline: chunk -> embed -> search."""
    # Create sample text
    text = " ".join(["word"] * 500)
    
    # Chunk
    chunks = create_chunks(text, chunk_size=100, overlap=20)
    assert len(chunks) > 0, "Should create chunks"
    
    # Embed
    embeddings, _ = embed_chunks(chunks)
    assert embeddings.shape[0] == len(chunks), "Should have embedding per chunk"
    
    # Store and search
    store = VectorStore(embeddings, chunks)
    query_embedding = embeddings[0:1]
    results, _ = store.search(query_embedding, k=3)
    
    assert len(results) == 3, "Should retrieve 3 results"
    print("✅ test_end_to_end_pipeline passed")


if __name__ == "__main__":
    print("=" * 60)
    print("RAG Pipeline Component Tests")
    print("=" * 60)
    
    tests = [
        test_text_chunker_basic,
        test_text_chunker_small_text,
        test_create_chunks_function,
        test_embedding_generator_single,
        test_embedding_generator_batch,
        test_embedding_dimension,
        test_vector_store_basic,
        test_vector_store_search,
        test_vector_store_k_parameter,
        test_end_to_end_pipeline,
    ]
    
    passed = 0
    failed = 0
    
    for test in tests:
        try:
            test()
            passed += 1
        except AssertionError as e:
            print(f"❌ {test.__name__} failed: {e}")
            failed += 1
        except Exception as e:
            print(f"❌ {test.__name__} error: {e}")
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)
    
    sys.exit(0 if failed == 0 else 1)
