# RAG-Based Document Q&A MVP 🎯

A production-ready Retrieval-Augmented Generation (RAG) system for document question-answering.

## 🎯 MVP Features

- **📄 PDF Upload & Extraction** - Extract text from PDFs using pdfplumber
- **✂️ Smart Text Chunking** - Overlapping chunks (300-500 words) for better context
- **🧠 Embeddings Generation** - Convert text chunks to vector embeddings using Sentence Transformers
- **🔍 Vector Search** - FAISS-based semantic similarity search
- **🤖 LLM Integration** - Answer generation using OpenAI's GPT API
- **💬 Streamlit UI** - Simple, intuitive web interface

## 🏗️ Architecture

```
PDF Upload
    ↓
Text Extraction (pdfplumber)
    ↓
Text Chunking (400 words, 100 overlap)
    ↓
Embeddings (Sentence Transformers)
    ↓
Vector Store (FAISS)
    ↓
User Query
    ↓
Similarity Search + Top-K Retrieval
    ↓
LLM Answer Generation (OpenAI)
    ↓
Final Answer to User
```

## 📦 Installation

### Prerequisites

- Python 3.8+
- OpenAI API key

### Setup

1. **Clone/Extract the project:**

   ```bash
   cd "RAG-based Document Q&A"
   ```

2. **Create a virtual environment:**

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. **Install dependencies:**

   ```bash
   pip install -r requirements.txt
   ```

4. **Configure environment:**
   ```bash
   cp .env.example .env
   # Edit .env and add your OpenAI API key
   ```

## 🚀 Usage

### Running the Streamlit App

```bash
streamlit run app.py
```

Then open http://localhost:8501 in your browser

### Example Workflow

1. Upload a PDF document
2. Wait for processing (chunking + embeddings)
3. Ask a question about the document
4. Get an answer grounded in the document content
5. View retrieved chunks for source context

### Python API Usage

```python
from src.rag_pipeline import RAGPipeline

# Initialize pipeline
pipeline = RAGPipeline()

# Load a document
num_chunks, num_embeddings = pipeline.load_document("path/to/document.pdf")

# Ask a question
answer, retrieved_chunks = pipeline.answer_question("What is the main topic?")

print(f"Answer: {answer}")
print(f"Sources: {retrieved_chunks}")
```

## 🧩 Project Structure

```
RAG-based Document Q&A/
├── app.py                          # Streamlit UI
├── requirements.txt                # Python dependencies
├── .env.example                    # Environment variables template
├── src/
│   ├── rag_pipeline.py            # Main RAG orchestration
│   └── components/
│       ├── pdf_extractor.py       # PDF text extraction
│       ├── text_chunker.py        # Text chunking logic
│       ├── embeddings.py          # Embedding generation
│       ├── vector_store.py        # Vector search (FAISS)
│       └── llm_interface.py       # LLM integration (OpenAI)
├── uploads/                        # Uploaded PDFs
└── data/                          # Data storage
```

## 🔧 Configuration

### RAG Pipeline Parameters

In `app.py` or when initializing `RAGPipeline`:

```python
pipeline = RAGPipeline(
    chunk_size=400,           # Words per chunk
    overlap=100,              # Overlapping words
    embedding_model="all-MiniLM-L6-v2",  # Sentence Transformer model
    llm_model="gpt-3.5-turbo" # OpenAI model
)
```

### Vector Search Parameters

- `k=3` - Number of chunks to retrieve (adjustable in answer_question)
- `chunk_size=400` - Optimal for GPT context windows
- `overlap=100` - Ensures context continuity

## 📊 Performance Notes

- **Embedding Model**: all-MiniLM-L6-v2 (fast, accurate, free)
- **Vector Search**: L2 distance with FAISS (in-memory)
- **LLM**: GPT-3.5-turbo (fast, cost-effective)
- **Processing Time**: ~2-3 seconds for typical PDF + 1-2 seconds per query

## ⚙️ What's NOT Included (Intentional MVP Choices)

❌ Multi-document indexing  
❌ Chat history persistence  
❌ Re-ranking models  
❌ Hybrid search (BM25 + vector)  
❌ Metadata filtering  
❌ Production vector DB (Pinecone, Weaviate)  
❌ Authentication / multi-user support  
❌ Rate limiting / caching

These are advanced features for future iterations.

## 🐛 Troubleshooting

### "OpenAI API key not found"

- Ensure `.env` file exists with `OPENAI_API_KEY=your_key`
- Check that the key is valid and has credits

### "No module named 'components'"

- Make sure you're running from the project root
- Check that `src/components/__init__.py` exists

### Slow embedding generation

- The model downloads on first run (~100MB)
- Subsequent runs are fast (cached locally)

### Out of memory errors

- Reduce `chunk_size` or process smaller PDFs
- FAISS stores everything in RAM by default

## 📈 Next Steps (Beyond MVP)

- [ ] Multi-document support
- [ ] Chat memory (ConversationalChain)
- [ ] Re-ranking with cross-encoders
- [ ] Hybrid search (BM25 + vector)
- [ ] Production vector DB (Pinecone)
- [ ] Authentication & user management
- [ ] Caching layers
- [ ] Advanced metrics & logging

## 📝 License

MIT License - Feel free to use for learning and projects!

## 🎓 Learning Value

This project demonstrates:

- RAG architecture patterns
- Vector embeddings & similarity search
- LLM prompt engineering
- Data preprocessing pipelines
- Full-stack integration (UI + NLP + API)
- Production Python practices

Perfect for:

- Interview preparation
- Portfolio projects
- Learning RAG workflows
- Building intelligent document systems
