# Setup and Installation Guide for RAG Document Q&A MVP

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- OpenAI API key (for GPT access)
- ~500MB disk space (for models)
- ~2GB RAM (minimum)

## Installation Steps

### Step 1: Set Up Virtual Environment

```bash
# On Windows
python -m venv venv
venv\Scripts\activate

# On macOS/Linux
python3 -m venv venv
source venv/bin/activate
```

### Step 2: Install Dependencies

```bash
pip install -r requirements.txt
```

This installs:

- **streamlit** - Web UI framework
- **pdfplumber** - PDF text extraction
- **sentence-transformers** - Embeddings generation
- **faiss-cpu** - Vector similarity search
- **openai** - LLM API integration
- **python-dotenv** - Environment variable management

**Note:** First run will download embedding models (~100MB). This is a one-time download.

### Step 3: Configure OpenAI API

1. Get your API key from https://platform.openai.com/account/api-keys
2. Copy `.env.example` to `.env`:
   ```bash
   cp .env.example .env  # macOS/Linux
   # OR manually create .env with content below
   ```
3. Edit `.env` and add your key:
   ```
   OPENAI_API_KEY=sk-your-actual-key-here
   ```

**Security Note:** Never commit `.env` to version control. It's in `.gitignore` for protection.

### Step 4: Verify Installation

```bash
python -c "import streamlit; import pdfplumber; import torch; print('✅ All dependencies installed')"
```

## Quick Start (3 ways)

### Option A: Interactive Streamlit UI (Recommended)

```bash
streamlit run app.py
```

Then:

1. Open http://localhost:8501
2. Upload a PDF
3. Ask questions
4. View answers with source chunks

### Option B: Command Line Test

```bash
python quick_start.py
```

Requires `sample.pdf` in project root.

### Option C: Python API

```python
from src.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.load_document("document.pdf")
answer, sources = pipeline.answer_question("What is the main topic?")
print(answer)
```

## Project Structure

```
RAG-based Document Q&A/
├── app.py                      # Streamlit web app
├── quick_start.py             # CLI test script
├── examples.py                # API usage examples
├── requirements.txt           # Python dependencies
├── README.md                  # Full documentation
├── SETUP.md                   # This file
├── .env.example               # Environment template
├── .gitignore                 # Git ignore rules
│
├── src/
│   ├── __init__.py
│   ├── rag_pipeline.py        # Main orchestration
│   └── components/
│       ├── __init__.py
│       ├── pdf_extractor.py   # PDF processing
│       ├── text_chunker.py    # Text splitting
│       ├── embeddings.py      # Embedding generation
│       ├── vector_store.py    # Vector search
│       └── llm_interface.py   # LLM integration
│
├── uploads/                   # Uploaded PDFs (created on first use)
└── data/                      # Data storage (created on first use)
```

## Troubleshooting

### Issue: "ModuleNotFoundError: No module named 'streamlit'"

**Solution:**

```bash
pip install -r requirements.txt
# OR individually:
pip install streamlit pdfplumber sentence-transformers faiss-cpu openai python-dotenv
```

### Issue: "OpenAI API key not found"

**Solutions:**

1. Check `.env` file exists in project root
2. Verify it contains: `OPENAI_API_KEY=sk-...`
3. Check the key is valid at https://platform.openai.com/account/api-keys
4. Ensure key has available credits/quota

### Issue: "ModuleNotFoundError: No module named 'src'"

**Solution:**

- Run scripts from project root directory
- Check `sys.path.insert(0, str(Path(__file__).parent / "src"))` is present in app.py

### Issue: Slow on first run

**Expected:** First run downloads ~100MB of embedding models. This is normal and one-time.

**Speed up:**

```bash
# Pre-download models
python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
```

### Issue: "CUDA not available" warnings

**Normal:** This is expected if GPU isn't available. CPU inference still works fine.

**No action needed** unless you want GPU acceleration (see Advanced Setup below).

### Issue: Out of memory processing large PDFs

**Solutions:**

1. Reduce chunk size: `chunk_size=300` instead of 400
2. Process one PDF at a time
3. Split large PDFs into smaller ones first
4. Increase available RAM

### Issue: Slow query response times

**Cause:** OpenAI API latency (typical: 1-3 seconds per query)

**Optimization:**

- Fewer retrieved chunks: `k=1` or `k=2` instead of 3
- Smaller chunk size: Fewer embeddings to process

## Configuration Tuning

### For Speed (Production)

```python
pipeline = RAGPipeline(
    chunk_size=300,    # Smaller chunks
    overlap=50,        # Less overlap
    embedding_model="all-MiniLM-L6-v2",  # Fast model
    llm_model="gpt-3.5-turbo"  # Fast model
)
```

### For Quality (Better Answers)

```python
pipeline = RAGPipeline(
    chunk_size=500,    # Larger context
    overlap=150,       # More overlap
    embedding_model="all-mpnet-base-v2",  # More accurate
    llm_model="gpt-4"  # Better reasoning
)
```

### For Cost Optimization

```python
pipeline = RAGPipeline(
    chunk_size=350,
    overlap=75,
    embedding_model="all-MiniLM-L6-v2",  # Free
    llm_model="gpt-3.5-turbo"  # Cheapest paid model
)
```

## Advanced Setup

### GPU Acceleration (CUDA)

```bash
# Uninstall CPU version
pip uninstall faiss-cpu

# Install GPU version (requires NVIDIA GPU + CUDA toolkit)
pip install faiss-gpu
```

### Using Alternative Models

**Sentence Transformers alternatives:**

```python
# Faster but less accurate
"all-MiniLM-L6-v2"  # Current choice

# Slower but more accurate
"all-mpnet-base-v2"
"multi-qa-mpnet-base-dot-v1"

# Lightweight
"all-TinyRoBERTa-L6-v2"
```

**LLM alternatives:**

```python
# Faster/cheaper
"gpt-3.5-turbo"  # Current choice

# Better reasoning
"gpt-4"

# Future
"gpt-4-turbo-preview"
```

### Docker (Optional)

```dockerfile
FROM python:3.10-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8501

CMD ["streamlit", "run", "app.py"]
```

Build and run:

```bash
docker build -t rag-qa .
docker run -p 8501:8501 -e OPENAI_API_KEY=sk-xxx rag-qa
```

## Development

### IDE Setup (VSCode)

1. Install Python extension
2. Select interpreter: `.venv` from project
3. Create `.vscode/settings.json`:

```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/venv/bin/python",
  "python.linting.enabled": true,
  "python.formatting.provider": "autopep8"
}
```

### Code Style (Optional)

```bash
# Format code
pip install black
black .

# Lint
pip install pylint
pylint src/
```

## Testing

```bash
# Run examples
python examples.py

# Interactive test
python quick_start.py

# Web app
streamlit run app.py
```

## Next Steps

1. **Upload your first PDF** and test the system
2. **Try different questions** to understand RAG behavior
3. **View retrieved chunks** to see retrieval quality
4. **Experiment with parameters** to optimize for your use case
5. **Integrate into your app** using the Python API

## Support

- **Issues:** Check README.md troubleshooting section
- **Examples:** See `examples.py` for usage patterns
- **API Docs:** Check docstrings in `src/components/`

## Performance Expectations

| Component            | Time     | Notes                 |
| -------------------- | -------- | --------------------- |
| PDF extraction       | 1-5s     | Depends on PDF size   |
| Chunking             | <1s      | Linear with text size |
| Embedding generation | 5-30s    | One-time per document |
| Query embedding      | <1s      | Cached model          |
| Vector search        | <100ms   | In-memory FAISS       |
| LLM generation       | 1-3s     | Network latency       |
| **Total per query**  | **2-4s** | After document loaded |

## Costs

- **Free:** PDF extraction, chunking, embeddings
- **Paid:** OpenAI API usage
  - ~GPT-3.5-turbo: $0.002 per query (typical context)
  - Budget: ~1000 queries for $2

## What's Next?

After mastering the MVP, consider:

- [ ] Add chat history (multi-turn conversations)
- [ ] Support multiple documents simultaneously
- [ ] Add re-ranking for better retrieval
- [ ] Implement caching layer
- [ ] Add metadata filtering
- [ ] Deploy to production (AWS/GCP/Azure)
- [ ] Add authentication & user management

Enjoy your RAG-based document Q&A system! 🎉
