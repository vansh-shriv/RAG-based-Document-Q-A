# Getting Started Guide

## 🚀 Quick 5-Minute Start

### 1. Install Dependencies

```bash
cd "RAG-based Document Q&A"
pip install -r requirements.txt
```

### 2. Set Up API Key

Create `.env` file in project root:

```
OPENAI_API_KEY=sk-your-key-here
```

Get key from: https://platform.openai.com/account/api-keys

### 3. Run the App

```bash
streamlit run app.py
```

Open http://localhost:8501 and upload a PDF!

---

## 📁 File Guide

### Main Entry Points

- `app.py` - Web UI (Streamlit)
- `quick_start.py` - CLI test
- `examples.py` - API usage examples
- `tests.py` - Component tests

### Core Components

```
src/
├── rag_pipeline.py          # Main orchestrator
└── components/
    ├── pdf_extractor.py     # Extract text from PDF
    ├── text_chunker.py      # Split into chunks
    ├── embeddings.py        # Generate vectors
    ├── vector_store.py      # Search vectors
    └── llm_interface.py      # Call OpenAI API
```

### Documentation

- `README.md` - Full documentation
- `SETUP.md` - Detailed setup guide
- This file - Quick reference

---

## 🎯 Usage Patterns

### Pattern 1: Web UI (Easiest)

```bash
streamlit run app.py
```

- Upload PDF
- Ask questions
- See sources

### Pattern 2: CLI (Quickest Test)

```bash
python quick_start.py
```

- Requires `sample.pdf` in root
- Shows output in terminal

### Pattern 3: Python API (For Integration)

```python
from src.rag_pipeline import RAGPipeline

pipeline = RAGPipeline()
pipeline.load_document("doc.pdf")
answer, sources = pipeline.answer_question("What is...?")
print(answer)
```

### Pattern 4: Run Tests

```bash
python tests.py
```

- Tests all components
- No PDF required
- Checks basic functionality

---

## 🔧 Configuration

### Minimal Setup

```python
pipeline = RAGPipeline()  # Uses defaults
```

### Optimized for Speed

```python
pipeline = RAGPipeline(
    chunk_size=300,
    overlap=50,
    embedding_model="all-MiniLM-L6-v2"
)
```

### Optimized for Quality

```python
pipeline = RAGPipeline(
    chunk_size=500,
    overlap=150,
    embedding_model="all-mpnet-base-v2",
    llm_model="gpt-4"
)
```

---

## 📊 What Happens Behind the Scenes

1. **PDF Processing** (pdf_extractor.py)
   - Extract text from PDF
   - Remove noise/formatting

2. **Chunking** (text_chunker.py)
   - Split into 400-word chunks
   - Add 100-word overlap
   - Creates ~10-50 chunks per document

3. **Embeddings** (embeddings.py)
   - Convert each chunk to 384-dim vector
   - Uses sentence-transformers model
   - One-time cost (~10-30 seconds)

4. **Vector Storage** (vector_store.py)
   - Store embeddings in FAISS
   - In-memory for speed

5. **Query Processing**
   - Convert question to embedding
   - Find top-3 similar chunks using L2 distance
   - Pass to OpenAI with prompt

6. **Answer Generation** (llm_interface.py)
   - Call OpenAI API
   - System prompt ensures grounded answers
   - Returns answer from model

---

## ❓ Common Questions

**Q: Do I need GPU?**  
A: No, CPU works fine. GPU speeds up embedding generation.

**Q: How much does this cost?**  
A: ~$0.002 per query with GPT-3.5-turbo (typical context)

**Q: Can I use different LLMs?**  
A: Yes! The code supports OpenAI. Easily extensible to other APIs.

**Q: What's the accuracy like?**  
A: Depends on document + question quality. Typically 80-95% for straightforward questions.

**Q: Can I use locally without OpenAI?**  
A: Yes, replace llm_interface.py with local LLM (Ollama, LLaMA, etc.)

---

## 🆘 Troubleshooting

| Problem                    | Solution                                            |
| -------------------------- | --------------------------------------------------- |
| "OpenAI API key not found" | Create `.env` with `OPENAI_API_KEY=sk-...`          |
| "ModuleNotFoundError"      | Run from project root, check requirements installed |
| Slow first run             | Models download (~100MB). Next runs cached.         |
| Out of memory              | Reduce chunk_size or process smaller PDFs           |
| Low quality answers        | Try larger k value (retrieve more chunks)           |

See `SETUP.md` for detailed troubleshooting.

---

## 📚 Next Steps

1. **Try it out**: Upload a PDF and ask questions
2. **Read examples.py**: See different usage patterns
3. **Check components**: Understand each module
4. **Expand it**: Add features like chat history, multi-doc support
5. **Deploy it**: Use Docker or cloud platforms

---

## 💡 Learning Resources

- **RAG**: https://en.wikipedia.org/wiki/Retrieval-augmented_generation
- **Embeddings**: https://huggingface.co/spaces/mteb/leaderboard
- **FAISS**: https://faiss.ai/
- **Streamlit**: https://docs.streamlit.io/
- **OpenAI API**: https://platform.openai.com/docs/

---

## 🌟 Resume Ready

This project demonstrates:

- ✅ RAG architecture implementation
- ✅ Vector embeddings & similarity search
- ✅ LLM API integration
- ✅ Full-stack data pipeline
- ✅ Production Python code
- ✅ UI/API design

Great for interviews and portfolio! 🎓

---

**Happy Querying! 🚀**
