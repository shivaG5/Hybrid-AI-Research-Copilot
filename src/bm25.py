from langchain_core.documents import Document
from langchain_community.retrievers import BM25Retriever
from typing import List

class BM25RetrieverManager:
    def __init__(self,k:int=4):
        self.k=k
        
    def create_retriever( 
    self,
    documents:List[Document]
    )->BM25Retriever:
        retreiver=BM25Retriever.from_documents(documents)
        retreiver.k=self.k
        return retreiver
        