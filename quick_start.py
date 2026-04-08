"""
Quick Start Guide - RAG Document Q&A
Run this script to test the RAG pipeline without Streamlit
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from rag_pipeline import RAGPipeline


def main():
    print("=" * 60)
    print("🚀 RAG Document Q&A - Quick Start Test")
    print("=" * 60)
    
    # Check for sample PDF
    sample_pdf = "sample.pdf"
    
    print("\n📋 Instructions:")
    print("1. Place a PDF file named 'sample.pdf' in the current directory")
    print("2. Set your OPENAI_API_KEY in .env file")
    print("3. Run: python quick_start.py")
    
    print("\n" + "=" * 60)
    print("Starting RAG Pipeline Test...")
    print("=" * 60)
    
    try:
        # Initialize pipeline
        print("\n🔧 Initializing RAG Pipeline...")
        pipeline = RAGPipeline()
        
        # Load document
        print(f"\n📄 Loading document: {sample_pdf}")
        if not Path(sample_pdf).exists():
            print(f"❌ Error: {sample_pdf} not found!")
            print("Please place a PDF file named 'sample.pdf' in the project root.")
            return
        
        num_chunks, num_embeddings = pipeline.load_document(sample_pdf)
        print(f"✅ Document loaded successfully!")
        print(f"   - Number of chunks: {num_chunks}")
        print(f"   - Embeddings generated: {num_embeddings}")
        
        # Example questions
        questions = [
            "What is the main topic of this document?",
            "Summarize the key points",
            "What are the important concepts?",
        ]
        
        print("\n" + "=" * 60)
        print("💬 Testing Q&A")
        print("=" * 60)
        
        for i, question in enumerate(questions[:1], 1):  # Test with first question
            print(f"\n❓ Question {i}: {question}")
            
            answer, retrieved_chunks = pipeline.answer_question(question, k=3)
            
            print(f"\n💡 Answer:\n{answer}")
            
            print(f"\n📖 Retrieved Chunks ({len(retrieved_chunks)}):")
            for j, chunk in enumerate(retrieved_chunks, 1):
                preview = chunk[:150] + "..." if len(chunk) > 150 else chunk
                print(f"\n[Chunk {j}]\n{preview}")
        
        print("\n" + "=" * 60)
        print("✅ Test completed successfully!")
        print("=" * 60)
        
        print("\n🎯 Next Steps:")
        print("1. For interactive UI: streamlit run app.py")
        print("2. For API integration: check src/rag_pipeline.py")
        print("3. For customization: edit configuration in RAGPipeline.__init__()")
    
    except Exception as e:
        print(f"\n❌ Error: {str(e)}")
        print("\nTroubleshooting:")
        print("1. Check that .env file exists and contains OPENAI_API_KEY")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Place a PDF file named 'sample.pdf' in the project root")
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
