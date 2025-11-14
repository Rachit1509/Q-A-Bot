import os
import sys
import warnings

warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'

import io

stderr_backup = sys.stderr
sys.stderr = io.StringIO()

from langchain.document_loaders import TextLoader
from langchain.text_splitter import CharacterTextSplitter
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.vectorstores import Chroma
from langchain.llms import Ollama
from langchain.chains import RetrievalQA

sys.stderr = stderr_backup


def initialize_system():
    print("\n🚀 Initializing AmbedkarGPT Q&A System...")
    print("-" * 50)
    
    print("\n📖 Step 1: Loading speech.txt...")
    loader = TextLoader("speech.txt", encoding="utf-8")
    documents = loader.load()
    print(f"✓ Loaded {len(documents)} document(s)")
    
    print("\n✂️  Step 2: Splitting text into chunks...")
    text_splitter = CharacterTextSplitter(
        chunk_size=200,
        chunk_overlap=50,
        separator="\n"
    )
    chunks = text_splitter.split_documents(documents)
    print(f"✓ Created {len(chunks)} text chunk(s)")
    
    print("\n🧠 Step 3: Creating embeddings (this may take a moment)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={'device': 'cpu'}
    )
    print("✓ Embeddings model loaded")
    
    print("\n💾 Step 4: Building vector store with ChromaDB...")
    persist_directory = "./chroma_db"
    
    stderr_backup = sys.stderr
    sys.stderr = io.StringIO()
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory
    )
    
    sys.stderr = stderr_backup
    print(f"✓ Vector store created with {len(chunks) * len(documents)} vectors")
    
    print("\n🤖 Step 5: Connecting to Ollama LLM (Mistral 7B)...")
    try:
        llm = Ollama(
            model="mistral",
            temperature=0.3
        )
        print("✓ Ollama LLM initialized")
    except Exception as e:
        print(f"❌ Error connecting to Ollama: {e}")
        print("\nPlease ensure Ollama is installed and running with Mistral:")
        print("  1. Install: curl -fsSL https://ollama.ai/install.sh | sh")
        print("  2. Pull model: ollama pull mistral")
        print("  3. Verify: ollama list")
        sys.exit(1)
    
    print("\n🔗 Step 6: Building RAG pipeline...")
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vectorstore.as_retriever(
            search_kwargs={"k": 3}
        ),
        return_source_documents=True,
        verbose=False
    )
    print("✓ QA chain ready")
    
    print("\n" + "=" * 50)
    print("✅ System initialization complete!")
    print("=" * 50)
    
    return qa_chain


def ask_question(qa_chain, question):
    print(f"\n❓ Question: {question}")
    print("-" * 50)
    
    try:
        stderr_backup = sys.stderr
        sys.stderr = io.StringIO()
        
        result = qa_chain({"query": question})
        
        sys.stderr = stderr_backup
        
        print(f"\n💬 Answer:\n{result['result']}")
    
    except Exception as e:
        print(f"❌ Error generating answer: {e}")


def main():
    print("\n" + "=" * 50)
    print("  AmbedkarGPT - Command-line Q&A System")
    print("  Based on Dr. B.R. Ambedkar's speech excerpt")
    print("=" * 50)
    
    qa_chain = initialize_system()
    
    print("\n\n🎯 You can now ask questions!")
    print("Type 'quit', 'exit', or 'q' to end the session.\n")
    
    while True:
        try:
            question = input("\n🙋 Your question: ").strip()
            
            if not question:
                print("⚠️  Please enter a question.")
                continue
            
            if question.lower() in ['quit', 'exit', 'q']:
                print("\n👋 Thank you for using AmbedkarGPT! Goodbye.")
                break
            
            ask_question(qa_chain, question)
        
        except KeyboardInterrupt:
            print("\n\n👋 Session interrupted. Goodbye!")
            break
        except EOFError:
            print("\n\n👋 Session ended. Goodbye!")
            break


if __name__ == "__main__":
    main()
