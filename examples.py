"""
Example usage of the RAG Pipeline API
Shows how to integrate RAG into your own application
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import RAGPipeline


def example_1_basic_usage():
    """Example 1: Basic usage - load document and ask questions"""
    print("\n" + "=" * 60)
    print("Example 1: Basic Usage")
    print("=" * 60)
    
    # Initialize pipeline
    pipeline = RAGPipeline()
    
    # Load a document
    pdf_path = "sample.pdf"
    try:
        num_chunks, num_embeddings = pipeline.load_document(pdf_path)
        print(f"✅ Loaded document with {num_chunks} chunks")
        
        # Ask a question
        question = "What is the main topic?"
        answer, sources = pipeline.answer_question(question, k=3)
        
        print(f"\nQuestion: {question}")
        print(f"Answer: {answer}")
    
    except FileNotFoundError:
        print(f"❌ File not found: {pdf_path}")


def example_2_custom_config():
    """Example 2: Custom configuration"""
    print("\n" + "=" * 60)
    print("Example 2: Custom Configuration")
    print("=" * 60)
    
    # Initialize with custom parameters
    pipeline = RAGPipeline(
        chunk_size=300,                    # Smaller chunks
        overlap=50,                        # Less overlap
        embedding_model="all-MiniLM-L6-v2",  # Efficient model
        llm_model="gpt-3.5-turbo"          # Cost-effective
    )
    
    print("✅ Pipeline initialized with custom config")
    print(f"   - Chunk size: 300 words")
    print(f"   - Overlap: 50 words")
    print(f"   - Embedding model: all-MiniLM-L6-v2")
    print(f"   - LLM model: gpt-3.5-turbo")


def example_3_batch_processing():
    """Example 3: Process multiple questions on the same document"""
    print("\n" + "=" * 60)
    print("Example 3: Batch Processing")
    print("=" * 60)
    
    pipeline = RAGPipeline()
    
    try:
        # Load once
        pipeline.load_document("sample.pdf")
        
        # Ask multiple questions
        questions = [
            "What are the key findings?",
            "Who are the authors?",
            "What methodology was used?",
        ]
        
        for i, q in enumerate(questions, 1):
            print(f"\nQuestion {i}: {q}")
            answer, _ = pipeline.answer_question(q, k=3)
            print(f"Answer: {answer[:200]}...")  # Truncate for display
    
    except FileNotFoundError:
        print("❌ File not found: sample.pdf")


def example_4_different_k_values():
    """Example 4: Experiment with different retrieval numbers (k)"""
    print("\n" + "=" * 60)
    print("Example 4: Different Retrieval Numbers (k)")
    print("=" * 60)
    
    pipeline = RAGPipeline()
    
    try:
        pipeline.load_document("sample.pdf")
        
        question = "What is mentioned in the introduction?"
        
        for k in [1, 3, 5]:
            print(f"\n🔍 Retrieving top-{k} chunks:")
            answer, sources = pipeline.answer_question(question, k=k)
            print(f"   Number of source chunks: {len(sources)}")
            print(f"   Answer length: {len(answer)} characters")
    
    except FileNotFoundError:
        print("❌ File not found: sample.pdf")


def example_5_error_handling():
    """Example 5: Proper error handling"""
    print("\n" + "=" * 60)
    print("Example 5: Error Handling")
    print("=" * 60)
    
    pipeline = RAGPipeline()
    
    # Try to ask without loading document
    try:
        answer, _ = pipeline.answer_question("What is this about?")
    except ValueError as e:
        print(f"✅ Caught expected error: {e}")
    
    # Try to load non-existent file
    try:
        pipeline.load_document("non_existent.pdf")
    except ValueError as e:
        print(f"✅ Caught expected error: {e}")
    
    # Try with invalid API key
    try:
        bad_pipeline = RAGPipeline(api_key="invalid_key")
        bad_pipeline.load_document("sample.pdf")
    except ValueError as e:
        print(f"✅ Caught expected error during generation: {str(e)[:50]}...")


def example_6_resetting_pipeline():
    """Example 6: Resetting pipeline between documents"""
    print("\n" + "=" * 60)
    print("Example 6: Resetting Pipeline")
    print("=" * 60)
    
    pipeline = RAGPipeline()
    
    print("Loading document 1...")
    print(f"Document loaded: {bool(pipeline.vector_store is not None)}")
    
    print("\nResetting pipeline...")
    pipeline.reset()
    print(f"Document cleared: {pipeline.vector_store is None}")
    
    print("Ready to load a new document")


if __name__ == "__main__":
    print("🎯 RAG Pipeline Examples")
    print("These examples demonstrate different ways to use the RAG pipeline")
    print("\n⚠️  Note: Examples 1, 3, 4, 5 require sample.pdf in the project root")
    print("    Examples 2 and 6 run without a PDF file\n")
    
    # Run all examples
    example_2_custom_config()
    example_6_resetting_pipeline()
    
    # Examples requiring PDF
    try:
        example_1_basic_usage()
        example_3_batch_processing()
        example_4_different_k_values()
        example_5_error_handling()
    except Exception as e:
        print(f"\n⚠️  Skipped PDF-dependent examples: {e}")
    
    print("\n" + "=" * 60)
    print("✅ Examples completed")
    print("=" * 60)
