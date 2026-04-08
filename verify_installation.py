"""
Simple test to verify all modules can be imported correctly
Run this to validate the installation
"""
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

print("🔍 Verifying RAG Pipeline Installation...\n")

errors = []

# Test imports
tests = [
    ("pdfplumber", "PDF extraction"),
    ("sentence_transformers", "Embeddings"),
    ("faiss", "Vector search"),
    ("openai", "LLM API"),
    ("streamlit", "Web UI"),
    ("dotenv", "Env config"),
]

print("📦 Checking dependencies...")
for module, description in tests:
    try:
        __import__(module)
        print(f"  ✅ {module:<25} ({description})")
    except ImportError as e:
        print(f"  ❌ {module:<25} ({description})")
        errors.append(f"{module}: {e}")

# Test internal imports
print("\n🔧 Checking RAG components...")
internal_imports = [
    ("components.pdf_extractor", "PDF text extraction"),
    ("components.text_chunker", "Text chunking"),
    ("components.embeddings", "Embedding generation"),
    ("components.vector_store", "Vector search"),
    ("components.llm_interface", "LLM integration"),
    ("rag_pipeline", "RAG pipeline orchestration"),
]

for module, description in internal_imports:
    try:
        __import__(module)
        print(f"  ✅ {module:<30} ({description})")
    except ImportError as e:
        print(f"  ❌ {module:<30} ({description})")
        errors.append(f"{module}: {e}")

# Summary
print("\n" + "=" * 60)
if errors:
    print(f"❌ Installation incomplete ({len(errors)} issues)")
    print("\nIssues found:")
    for error in errors:
        print(f"  - {error}")
    print("\nRun: pip install -r requirements.txt")
    sys.exit(1)
else:
    print("✅ All components verified successfully!")
    print("\n🚀 Ready to use!")
    print("\nNext steps:")
    print("  1. Create .env file with OPENAI_API_KEY")
    print("  2. Run: streamlit run app.py")
    print("  3. Upload a PDF and start asking questions!")
    sys.exit(0)
