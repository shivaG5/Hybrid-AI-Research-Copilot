from typing import List,Tuple
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
class ParentDocumentSplitter:
    def __init__(
        self,
        parent_chunk_size:int=2000,
        parent_chunk_overlap:int=200,
        child_chunk_size:int=500,
        child_chunk_overlap:int=100,
        ):
        self.parent_splitter=RecursiveCharacterTextSplitter(
            chunk_size=parent_chunk_size,
            chunk_overlap=parent_chunk_overlap,
        )
        self.child_splitter=RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size,
            chunk_overlap=child_chunk_overlap,
        )
    def split_document(
        self,
        documents:List[Document],
    )->Tuple[List[Document],List[Document]]:
        parent_documents=self.parent_splitter.split_documents(documents)
        child_documents=[]
        for parent_id,parent_doc in enumerate(parent_documents):
            children=self.child_splitter.create_documents(
                [parent_doc.page_content]
            )
            for child in children:
                child.metadata=parent_doc.metadata.copy()
                child.metadata["parent_id"]=parent_id
                child_documents.append(child)
        return parent_documents,child_documents

                