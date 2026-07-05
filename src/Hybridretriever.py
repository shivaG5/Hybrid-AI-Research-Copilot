from typing import List
from langchain_core.documents import Document
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever

class HybridRetriever:
    def __init__(
        self,
        faiss_db:FAISS,
        bm25:BM25Retriever,
        k:int=4,
    )->None:
        self.faiss_db=faiss_db
        self.bm25=bm25
        self.k=k
        
    def retriever(self,query:str)->List[Document]:
        dense_doc=self.faiss_db.similarity_search(
            query,
            k=self.k
        )
        sparse_docs=self.bm25.invoke(query)
        combined=[]
        seen=set()
        
        for doc in dense_doc+sparse_docs:
            key=(
                doc.metadata.get("document_id"),
                doc.metadata.get("page"),
                doc.page_content[:100],
            )
            if key not in seen:
                seen.add(key)
                combined.append(doc)
        
        return combined