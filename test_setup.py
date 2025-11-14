import sys

def test_imports():
    print("Testing AmbedkarGPT Setup...")
    print("=" * 50)
    
    tests_passed = 0
    tests_failed = 0
    
    try:
        from langchain.document_loaders import TextLoader
        from langchain.text_splitter import CharacterTextSplitter
        from langchain.embeddings import HuggingFaceEmbeddings
        from langchain.vectorstores import Chroma
        from langchain.llms import Ollama
        from langchain.chains import RetrievalQA
        print("[PASS] LangChain imports successful")
        tests_passed += 1
    except ImportError as e:
        print(f"[FAIL] LangChain import failed: {e}")
        tests_failed += 1
    
    try:
        import os
        if os.path.exists("speech.txt"):
            print("[PASS] speech.txt found")
            tests_passed += 1
        else:
            print("[FAIL] speech.txt not found")
            tests_failed += 1
    except Exception as e:
        print(f"[FAIL] File check failed: {e}")
        tests_failed += 1
    
    try:
        import chromadb
        print("[PASS] ChromaDB import successful")
        tests_passed += 1
    except ImportError as e:
        print(f"[FAIL] ChromaDB import failed: {e}")
        tests_failed += 1
    
    try:
        import sentence_transformers
        print("[PASS] Sentence-transformers import successful")
        tests_passed += 1
    except ImportError as e:
        print(f"[FAIL] Sentence-transformers import failed: {e}")
        tests_failed += 1
    
    print("\n" + "=" * 50)
    print(f"Tests Passed: {tests_passed}")
    print(f"Tests Failed: {tests_failed}")
    
    if tests_failed == 0:
        print("\nAll tests passed! You're ready to run main.py")
        print("\nNext steps:")
        print("1. Ensure Ollama is running: ollama serve")
        print("2. Verify Mistral model: ollama list")
        print("3. Run the application: python main.py")
        return True
    else:
        print("\nSome tests failed. Please install missing dependencies:")
        print("pip install -r requirements.txt")
        return False

if __name__ == "__main__":
    success = test_imports()
    sys.exit(0 if success else 1)
