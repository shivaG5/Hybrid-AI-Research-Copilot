from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

class DocumentSplitter:
    """Splits documents into smaller chunks while preserving the context"""
    
    def __init__(
        self,
        chunk_size:int=1000,
        chunk_overlap:int=200,
    )->None:
        self.text_splitters=RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )
    def split_documents(self,documents:List[Document])->List[Document]:
        """split documents into chunks
        Returns:
           List[Document]
        """
        chunks=self.text_splitters.split_documents(documents)
        print("="*60)
        print(f"Original pages: {len(documents)}")
        print(f"Chunks created: {len(chunks)}")
        print("="*60)
        return chunks