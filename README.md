# AmbedkarGPT-Intern-Task

A command-line Q&A system that answers questions based on Dr. B.R. Ambedkar's speech excerpt using RAG (Retrieval-Augmented Generation) architecture.

## 📋 Project Overview

This project demonstrates a functional RAG pipeline using:
- **LangChain** for orchestration
- **ChromaDB** for vector storage
- **HuggingFace Embeddings** (sentence-transformers/all-MiniLM-L6-v2)
- **Ollama with Mistral 7B** as the LLM

The system ingests text from `speech.txt`, creates embeddings, stores them in a local vector database, and uses semantic search to retrieve relevant context for answering user questions.

## 🚀 Features

- ✅ Fully local execution (no API keys required)
- ✅ Free and open-source components
- ✅ Interactive command-line interface
- ✅ Clean output without technical warnings
- ✅ Well-documented and commented code

## 📁 Project Structure

```
AmbedkarGPT-Intern-Task/
│
├── main.py              # Main application code
├── speech.txt           # Dr. Ambedkar's speech excerpt
├── requirements.txt     # Python dependencies
├── README.md           # This file
└── chroma_db/          # Vector store (created on first run)
```

## 🛠️ Prerequisites

Before running this project, ensure you have:

1. **Python 3.8+** installed
2. **Ollama** installed with Mistral 7B model

### Install Ollama (if not already installed)

**On Linux/macOS:**
```bash
curl -fsSL https://ollama.ai/install.sh | sh
```

**On Windows:**
Download from [ollama.ai](https://ollama.ai/) and install.

### Pull Mistral 7B Model

```bash
ollama pull mistral
```

Verify installation:
```bash
ollama list
```

You should see `mistral` in the list of models.

## 📦 Installation

1. **Clone this repository:**
   ```bash
   git clone https://github.com/yourusername/AmbedkarGPT-Intern-Task.git
   cd AmbedkarGPT-Intern-Task
   ```

2. **Create a virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

   This will install:
   - LangChain (framework for RAG pipeline)
   - ChromaDB (vector database)
   - Sentence-transformers (embeddings)
   - Ollama Python client

## 🎯 Usage

Run the application:

```bash
python main.py
```

### Example Session

```
==================================================
  AmbedkarGPT - Command-line Q&A System
  Based on Dr. B.R. Ambedkar's speech excerpt
==================================================
🚀 Initializing AmbedkarGPT Q&A System...
--------------------------------------------------
📖 Step 1: Loading speech.txt...
✓ Loaded 1 document(s)

✂️  Step 2: Splitting text into chunks...
✓ Created 5 text chunk(s)

🧠 Step 3: Creating embeddings (this may take a moment)...
✓ Embeddings model loaded

💾 Step 4: Building vector store with ChromaDB...
✓ Vector store created with 5 vectors

🤖 Step 5: Connecting to Ollama LLM (Mistral 7B)...
✓ Ollama LLM initialized

🔗 Step 6: Building RAG pipeline...
✓ QA chain ready

==================================================
✅ System initialization complete!
==================================================


🎯 You can now ask questions!
Type 'quit', 'exit', or 'q' to end the session.

🙋 Your question: What is the real enemy according to the speech?
--------------------------------------------------

💬 Answer:
According to the speech, the real enemy is the belief in the shastras.

🙋 Your question: quit
👋 Thank you for using AmbedkarGPT! Goodbye.
```

## 🔍 How It Works

1. **Document Loading**: Reads the speech from `speech.txt`
2. **Text Splitting**: Breaks the text into smaller, overlapping chunks
3. **Embeddings Creation**: Converts text chunks into numerical vectors using sentence-transformers
4. **Vector Storage**: Stores embeddings in ChromaDB for efficient retrieval
5. **Question Processing**: When you ask a question:
   - Your question is converted to an embedding
   - ChromaDB finds the most relevant text chunks
   - Relevant chunks + your question are sent to Mistral 7B
   - The LLM generates an answer based on the context

## 📝 Key Components Explained

### main.py
- `initialize_system()`: Sets up the RAG pipeline
- `ask_question()`: Processes user queries
- `main()`: Interactive CLI loop

### LangChain Components Used
- `TextLoader`: Loads text files
- `CharacterTextSplitter`: Splits text into chunks
- `HuggingFaceEmbeddings`: Creates vector embeddings
- `Chroma`: Vector database for semantic search
- `Ollama`: LLM interface
- `RetrievalQA`: Combines retrieval and generation

## 🔧 Customization

### Adjust Chunk Size
In `main.py`, modify:
```python
text_splitter = CharacterTextSplitter(
    chunk_size=200,      # Increase for longer chunks
    chunk_overlap=50,    # Increase for more context overlap
)
```

### Change Number of Retrieved Chunks
```python
retriever=vectorstore.as_retriever(
    search_kwargs={"k": 3}  # Change to retrieve more/fewer chunks
)
```

### Adjust LLM Temperature
```python
llm = Ollama(
    model="mistral",
    temperature=0.3  # 0 = deterministic, 1 = creative
)
```

## 🐛 Troubleshooting

### "Ollama connection failed"
- Ensure Ollama is running: `ollama serve`
- Verify Mistral is installed: `ollama list`
- Re-pull the model: `ollama pull mistral`

### "speech.txt not found"
- Ensure `speech.txt` is in the same directory as `main.py`

### "Module not found" errors
- Activate your virtual environment
- Reinstall dependencies: `pip install -r requirements.txt`

### Slow first run
- The first run downloads the embedding model (~80MB)
- Subsequent runs will be faster

## 📚 Dependencies

- `langchain`: RAG pipeline orchestration
- `langchain-community`: Community extensions
- `chromadb`: Vector database
- `sentence-transformers`: Embedding models
- `ollama`: Python client for Ollama

## 🎓 Learning Resources

- [LangChain Documentation](https://python.langchain.com/)
- [ChromaDB Documentation](https://docs.trychroma.com/)
- [Ollama Documentation](https://ollama.ai/)
- [RAG Concept Explained](https://www.pinecone.io/learn/retrieval-augmented-generation/)

## 👤 Author

AI Intern Candidate for Kalpit Pvt Ltd

## 📄 License

This project is created as part of the hiring assignment for Kalpit Pvt Ltd, UK.

## 🙏 Acknowledgments

- Speech excerpt from Dr. B.R. Ambedkar's "Annihilation of Caste"
- LangChain team for the excellent framework
- Ollama team for making LLMs accessible
- HuggingFace for open-source embeddings

---

**Note**: This is a prototype demonstrating RAG fundamentals. For production use, consider:
- Error handling improvements
- Logging and monitoring
- Performance optimizations
- User authentication
- Web interface
- Database persistence strategies
