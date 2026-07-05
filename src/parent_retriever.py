from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from src.parent_store import ParentDocumentStore

class ParentRetriever:
    def __init__(
        self,
        vectorestore:FAISS,
        parent_store:ParentDocumentStore
        ,k:int=4
    ):
        self.vectorstore=vectorestore
        self.parent_store=parent_store
        self.k=k
    
    def retriever(
        self,
        query: str,
    )->List[Document]:
        child_docs=self.vectorstore.similarity_search(
            query,
            k=self.k,
        )
        parent_docs=[]
        seen=set()
        for child in child_docs:
            parent_id=child.metadata["parent_id"]
            if parent_id not in seen:
                seen.add(parent_id)
                parent_docs.append(
                    self.parent_store.get_document(parent_id)
                )
        return parent_docs
        