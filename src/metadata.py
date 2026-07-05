from pathlib import Path
from typing import List
from langchain_core.documents import Document

class MetadataProcessor:
    """Standraize metadata for all loaded documents"""
    
    def process_documents(self,documents:List[Document])->List[Document]:
        processed_documents=[]
        document_ids={}
        for document in documents:
            metadata=document.metadata
            source=Path(metadata.get("source",""))
            paper_name = metadata.get("title") or source.stem
            
            if paper_name not in document_ids:
                document_ids[paper_name]=(f"doc_{len(document_ids)+1:03}")
            
            metadata.update(
                {
                    "document_id":document_ids[paper_name],
                    "paper_name":paper_name,
                    "source":source.name,
                    "page":metadata.get("page",0),
                    "total_pages":metadata.get("total_pages",0),
                    "author":metadata.get("author","Unknown"),
                    "year":metadata.get("created","Unknown")         
                }
            )
            processed_documents.append(document)
        return processed_documents