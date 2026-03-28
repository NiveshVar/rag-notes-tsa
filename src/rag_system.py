import os
import time
import re
from typing import List, Dict, Any
import numpy as np
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
import google.generativeai as genai
import threading
from concurrent.futures import ThreadPoolExecutor

class PDFNotesRAG:
    def __init__(self, notes_directory, persist_directory="./faiss_index"):
        self.notes_directory = notes_directory
        self.persist_directory = persist_directory
        self.documents = []
        self.chunks = []
        self.vector_store = None
        self.embeddings = None
        self.genai_model = None
        self._cache = {}
        self.cache_lock = threading.Lock()
    
    def _correct_spelling_with_llm(self, query: str) -> str:
        """Simple spelling correction"""
        if query and query == query.lower() and len(query.split()) <= 5:
            return query.capitalize()
        return query
    
    def _extract_main_topic(self, conversation_context: List[str]) -> str:
        """Extract main topic from conversation history"""
        if not conversation_context:
            return ""
        
        user_messages = []
        for ctx in conversation_context:
            if ctx.startswith('User:'):
                user_msg = ctx.replace('User: ', '').strip()
                if user_msg and len(user_msg.split()) > 1:
                    user_messages.append(user_msg)
        
        for msg in reversed(user_messages):
            if len(msg.split()) > 1 and not self._is_follow_up_question(msg, []):
                clean_msg = msg.replace('?', '').strip()
                words = clean_msg.split()
                if len(words) >= 2:
                    main_topic = " ".join(words[:min(4, len(words))])
                    return main_topic
        
        return ""
    
    def _is_follow_up_question(self, question: str, conversation_context: List[str]) -> bool:
        """Check if this is a follow-up question"""
        question_lower = question.lower().strip()
        is_short = len(question.split()) <= 3
        is_question = "?" in question
        lacks_context = not any(word in question_lower for word in 
                              ['what', 'how', 'why', 'when', 'where', 'which', 'explain', 'describe', 'tell'])
        
        return is_short and is_question and lacks_context
    
    def _build_search_query(self, question: str, conversation_context: List[str] = None) -> tuple:
        """Build search query with context awareness"""
        corrected_question = self._correct_spelling_with_llm(question)
        
        is_follow_up = self._is_follow_up_question(question, conversation_context)
        
        if is_follow_up and conversation_context:
            main_topic = self._extract_main_topic(conversation_context)
            if main_topic:
                enhanced_query = f"{main_topic} {corrected_question}"
                return enhanced_query, corrected_question, True
        
        return corrected_question, corrected_question, False
    
    def _calculate_confidence(self, question: str, documents: List[Document], answer: str, is_follow_up: bool = False) -> float:
        """Calculate confidence score"""
        if not documents:
            return 0.0
        
        scores = []
        
        # 1. Semantic similarity score
        try:
            query_embedding = self.embeddings.embed_query(question)
            doc_embeddings = [self.embeddings.embed_query(doc.page_content) for doc in documents]
            
            similarity_scores = []
            for doc_emb in doc_embeddings:
                if len(doc_emb) == len(query_embedding):
                    similarity = np.dot(doc_emb, query_embedding) / (
                        np.linalg.norm(doc_emb) * np.linalg.norm(query_embedding)
                    )
                    similarity_scores.append(max(0, similarity))
            
            if similarity_scores:
                scores.append(np.mean(similarity_scores) * 100)
        except Exception as e:
            print(f"Similarity calculation error: {e}")
        
        # 2. Keyword overlap score
        question_words = set(question.lower().split())
        common_words = {'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for', 'of', 'with', 'by', '?'}
        question_words = question_words - common_words
        
        overlap_scores = []
        for doc in documents:
            doc_words = set(doc.page_content.lower().split())
            doc_words = doc_words - common_words
            
            if question_words:
                overlap = len(question_words.intersection(doc_words)) / len(question_words)
                overlap_scores.append(overlap * 100)
        
        if overlap_scores:
            scores.append(np.mean(overlap_scores))
        
        # 3. Answer quality heuristic
        answer_length = len(answer.split())
        if 15 <= answer_length <= 400:
            scores.append(80)
        elif answer_length > 400:
            scores.append(60)
        else:
            scores.append(40)
        
        # 4. Source quality
        quality_scores = []
        for doc in documents:
            quality = doc.metadata.get('quality_score', 75)
            quality_scores.append(quality)
        
        if quality_scores:
            scores.append(np.mean(quality_scores))
        
        # 5. Boost for follow-up questions
        if is_follow_up:
            scores.append(75)
        
        final_confidence = np.mean(scores) if scores else 50.0
        return min(100.0, max(0.0, final_confidence))
    
    def _enhance_prompt_with_context(self, context: str, question: str, conversation_context: List[str] = None, explanation_mode: str = "technical", is_follow_up: bool = False) -> str:
        """Enhanced prompt for clean answers"""
        
        context_section = ""
        if conversation_context and len(conversation_context) > 2:
            recent_context = "\n".join(conversation_context[-4:])
            context_section = f"""
PREVIOUS CONVERSATION CONTEXT:
{recent_context}

"""
        
        mode_instruction = "Use detailed medical terminology and be precise." if explanation_mode == "technical" else "Explain in simple, easy-to-understand language for patients."
        
        follow_up_instruction = "This is a follow-up question. Please maintain context from the previous conversation about the same topic." if is_follow_up else ""
        
        enhanced_prompt = f"""{context_section}You are a medical study assistant. Answer the question based ONLY on the provided study notes.

QUESTION: {question}
{follow_up_instruction}

STUDY NOTES CONTEXT:
{context}

{mode_instruction}

IMPORTANT INSTRUCTIONS:
1. Answer using ONLY the information from the study notes above
2. If the information isn't in the notes, say exactly: "I cannot find this information in my study notes."
3. Do NOT make up or hallucinate any information
4. Be comprehensive but concise
5. Include relevant medical details from the context
6. DO NOT include citations or source references in your answer text
7. Provide a clean, readable answer without any [Unit: X, Page: Y] formatting
8. Focus on delivering clear medical information

ANSWER:"""
        
        return enhanced_prompt
    
    def load_pdfs(self):
        """Load all PDF files from the data directory"""
        cache_key = "loaded_pdfs"
        with self.cache_lock:
            if cache_key in self._cache:
                self.documents = self._cache[cache_key]
                return self.documents
        
        print("Loading PDF notes...")
        
        def load_single_pdf(filename):
            if filename.endswith('.pdf'):
                file_path = os.path.join(self.notes_directory, filename)
                try:
                    loader = PyPDFLoader(file_path)
                    pdf_documents = loader.load()
                    
                    for doc in pdf_documents:
                        doc.metadata.update({
                            'unit': filename.replace('.pdf', ''),
                            'source': filename,
                            'quality_score': self._calculate_document_quality(doc.page_content)
                        })
                    
                    print(f"✅ Successfully loaded {filename} ({len(pdf_documents)} pages)")
                    return pdf_documents
                except Exception as e:
                    print(f"❌ Error loading {filename}: {e}")
                    return []
            return []
        
        with ThreadPoolExecutor(max_workers=4) as executor:
            results = list(executor.map(load_single_pdf, os.listdir(self.notes_directory)))
        
        for pdf_docs in results:
            self.documents.extend(pdf_docs)
        
        with self.cache_lock:
            self._cache[cache_key] = self.documents
        
        print(f"\n📊 Total documents loaded: {len(self.documents)}")
        return self.documents

    def _calculate_document_quality(self, content: str) -> float:
        """Calculate quality score for a document"""
        score = 75.0
        content_length = len(content)
        if content_length > 500:
            score += 10
        elif content_length < 100:
            score -= 20
        
        if '\n\n' in content:
            score += 5
        if any(char.isdigit() for char in content):
            score += 5
        
        return min(100.0, max(0.0, score))

    def chunk_documents(self, chunk_size=800, chunk_overlap=150):
        """Split documents into smaller chunks"""
        cache_key = f"chunks_{chunk_size}_{chunk_overlap}"
        with self.cache_lock:
            if cache_key in self._cache:
                self.chunks = self._cache[cache_key]
                return self.chunks
        
        print("\nChunking documents...")
        
        if not self.documents:
            self.load_pdfs()
        
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
        
        self.chunks = text_splitter.split_documents(self.documents)
        
        with self.cache_lock:
            self._cache[cache_key] = self.chunks
        
        print(f"✅ Created {len(self.chunks)} chunks from {len(self.documents)} pages")
        return self.chunks

    def setup_vector_store(self, force_recreate=False):
        """Create embeddings and vector store using FAISS"""
        print("\n🚀 Setting up FAISS vector store...")
        
        self.embeddings = HuggingFaceEmbeddings(
            model_name="sentence-transformers/all-MiniLM-L6-v2",
            model_kwargs={'device': 'cpu'},
            encode_kwargs={'normalize_embeddings': True}
        )
        print("✅ Embedding model loaded")
        
        faiss_index_path = self.persist_directory
        faiss_files_exist = (
            os.path.exists(faiss_index_path) and 
            any(fname.endswith('.faiss') for fname in os.listdir(faiss_index_path))
        )
        
        if faiss_files_exist and not force_recreate:
            print("📂 Loading existing FAISS index...")
            try:
                self.vector_store = FAISS.load_local(
                    faiss_index_path, 
                    self.embeddings,
                    allow_dangerous_deserialization=True
                )
                _ = self.vector_store.similarity_search("test", k=1)
                print("✅ FAISS index loaded successfully")
                return self.vector_store
            except Exception as e:
                print(f"❌ Error loading FAISS index: {e}")
                force_recreate = True
        
        print("🛠️ Creating new FAISS index from PDFs...")
        
        if not self.chunks:
            self.chunk_documents()
        
        self.vector_store = FAISS.from_documents(
            documents=self.chunks,
            embedding=self.embeddings
        )
        
        os.makedirs(faiss_index_path, exist_ok=True)
        self.vector_store.save_local(faiss_index_path)
        print("✅ FAISS index created and saved")
        
        return self.vector_store

    def setup_gemini_llm(self, api_key):
        """Setup Google Gemini LLM"""
        try:
            genai.configure(api_key=api_key)
            self.genai_model = genai.GenerativeModel('gemini-2.0-flash')
            
            test_response = self.genai_model.generate_content("Say 'TEST OK'")
            
            if test_response and test_response.text:  
                print("✅ Google Gemini AI loaded successfully!")
                return True
            else:
                print("❌ Test response was empty")
                return False
                
        except Exception as e:
            print(f"❌ Error setting up Gemini: {e}")
            return False

    def ask_question(self, question: str, conversation_context: List[str] = None, explanation_mode: str = "technical", k: int = 5):
        """Main method to ask questions - optimized for API"""
        if self.vector_store is None:
            return {"error": "Please setup vector store first!"}
        
        start_time = time.time()
        
        # Build search query
        search_query, corrected_query, is_follow_up = self._build_search_query(question, conversation_context)
        
        # Retrieve documents using FAISS
        relevant_docs = self.vector_store.similarity_search(search_query, k=k)
        
        context = "\n\n".join([doc.page_content for doc in relevant_docs])
        
        if not context.strip():
            return {
                "answer": "I cannot find this information in my study notes.",
                "sources": []
            }
        
        # Generate answer
        if self.genai_model:
            enhanced_prompt = self._enhance_prompt_with_context(
                context, 
                question,
                conversation_context,
                explanation_mode,
                is_follow_up
            )
            
            try:
                response = self.genai_model.generate_content(enhanced_prompt)
                
                if response and response.text:
                    answer_text = response.text.strip()
                    
                    # Calculate confidence (for internal use)
                    confidence = self._calculate_confidence(question, relevant_docs, answer_text, is_follow_up)
                    
                    processing_time = time.time() - start_time
                    print(f"⏱️ Query processed in {processing_time:.2f}s | Confidence: {confidence:.1f}%")
                    
                    return {
                        "answer": answer_text,
                        "sources": relevant_docs,
                        "confidence": confidence
                        
                    }
                else:
                    return {
                        "answer": "I couldn't generate an answer. Here's the relevant context from your notes:\n\n" + context,
                        "sources": relevant_docs
                    }
            except Exception as e:
                return {
                    "answer": f"Error generating AI answer: {str(e)}",
                    "sources": relevant_docs
                }
        else:
            return {
                "answer": f"Relevant information from your notes:\n\n{context}",
                "sources": relevant_docs
            }