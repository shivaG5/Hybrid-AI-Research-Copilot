from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_huggingface import HuggingFaceEmbeddings
from typing import List
from pathlib import Path

class VectorStore:
    
    def __init__(self,embedding_model:HuggingFaceEmbeddings):
        self.embedding_model=embedding_model
        
    def create_vectorstore(
        self,
        documents:List[Document],
    )->FAISS:
        
        vectorstore=FAISS.from_documents(
            documents=documents,
            embedding=self.embedding_model
        )
        return vectorstore
    def save_vectorstore(
        self,
        vectorstore:FAISS,
        path:str="data/faiss_index"
    )->None:
        vectorstore.save_local(path)
    def load_vectorstore(
        self,
        path:str="data/faiss_index"
    )->FAISS:
        return FAISS.load_local(
            path,
            self.embedding_model,
            allow_dangerous_deserialization=True
        )
    def vectorstore_exists(
        self,
        path:str="data/faiss_index",
    )->bool:
        return(
            Path(path).exists()
            and Path(path,"index.faiss").exists()
            and Path(path,"index.pkl").exists()
        )
        