"""
RAG pipeline for domain knowledge retrieval.
Phase 3: Build knowledge base and retrieve relevant domain context.
"""

import os
from pathlib import Path
from typing import List, Optional

from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import (
    TextLoader,
    CSVLoader,
    DirectoryLoader,
)
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


# === Configuration ===
DEFAULT_CHUNK_SIZE = 512
DEFAULT_CHUNK_OVERLAP = 50
DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_COLLECTION_NAME = "domain_knowledge"


def load_knowledge_documents(kb_dir: str) -> list:
    """
    Load all documents from the knowledge_base directory.
    Supports: .txt, .csv, .md files
    """
    documents = []
    kb_path = Path(kb_dir)
    
    for file_path in kb_path.rglob("*"):
        if file_path.suffix == '.txt':
            loader = TextLoader(str(file_path), encoding='utf-8')
            documents.extend(loader.load())
        elif file_path.suffix == '.csv':
            loader = CSVLoader(str(file_path), encoding='utf-8')
            documents.extend(loader.load())
        elif file_path.suffix == '.md':
            loader = TextLoader(str(file_path), encoding='utf-8')
            documents.extend(loader.load())
    
    print(f"Loaded {len(documents)} documents from {kb_dir}")
    return documents


def chunk_documents(
    documents: list,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list:
    """Split documents into chunks using recursive character splitting."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"Split into {len(chunks)} chunks (size={chunk_size}, overlap={chunk_overlap})")
    return chunks


def create_vector_store(
    chunks: list,
    persist_directory: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Create a ChromaDB vector store from document chunks."""
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={'device': 'cpu'},
    )
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=persist_directory,
        collection_name=collection_name,
    )
    
    print(f"Created vector store at {persist_directory} with {len(chunks)} vectors")
    return vectorstore


def load_vector_store(
    persist_directory: str,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> Chroma:
    """Load an existing ChromaDB vector store."""
    embeddings = HuggingFaceEmbeddings(
        model_name=embedding_model,
        model_kwargs={'device': 'cpu'},
    )
    
    vectorstore = Chroma(
        persist_directory=persist_directory,
        embedding_function=embeddings,
        collection_name=collection_name,
    )
    
    return vectorstore


def retrieve_context(
    vectorstore: Chroma,
    query: str,
    k: int = 5,
) -> List[str]:
    """
    Retrieve top-k relevant document chunks for a given query.
    
    Returns:
        List of document text strings
    """
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    results = retriever.invoke(query)
    
    contexts = [doc.page_content for doc in results]
    return contexts


def build_rag_pipeline(
    kb_dir: str,
    persist_dir: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
    embedding_model: str = DEFAULT_EMBEDDING_MODEL,
) -> Chroma:
    """
    End-to-end: Load docs → Chunk → Embed → Store.
    Returns the vector store ready for retrieval.
    """
    # Step 1: Load documents
    documents = load_knowledge_documents(kb_dir)
    
    if not documents:
        raise ValueError(f"No documents found in {kb_dir}")
    
    # Step 2: Chunk
    chunks = chunk_documents(documents, chunk_size, chunk_overlap)
    
    # Step 3: Create vector store
    vectorstore = create_vector_store(chunks, persist_dir, embedding_model)
    
    return vectorstore


if __name__ == "__main__":
    print("RAG Pipeline module loaded successfully.")
    print(f"Default embedding model: {DEFAULT_EMBEDDING_MODEL}")
    print(f"Default chunk size: {DEFAULT_CHUNK_SIZE}")
    print(f"Default chunk overlap: {DEFAULT_CHUNK_OVERLAP}")
