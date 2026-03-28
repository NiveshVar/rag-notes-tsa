from src.rag_system import PDFNotesRAG
import os
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

def build_small_database():
    print(" Building SMALL test database...")
    
    # Create temporary data folder with just 1-2 PDFs
    test_data_dir = "./data_test"
    os.makedirs(test_data_dir, exist_ok=True)
    
    # Copy just 1-2 small PDFs for testing
    import shutil
    pdfs_to_test = ["Dentistry.pdf", "InfectiousDisease.pdf"]  # Choose smaller ones
    
    for pdf in pdfs_to_test:
        src = f"./data/{pdf}"
        dst = f"{test_data_dir}/{pdf}"
        if os.path.exists(src):
            shutil.copy2(src, dst)
            print(f"📄 Copied {pdf} to test folder")
    
    # Build with just these 2 PDFs
    rag = PDFNotesRAG(test_data_dir)
    rag.setup_vector_store(force_recreate=True)
    rag.setup_gemini_llm(os.getenv("GEMINI_API_KEY"))
    
    print(" Small test database built successfully!")

if __name__ == "__main__":
    build_small_database()