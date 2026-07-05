from typing import Dict,List
from langchain_core.documents import Document
class ParentDocumentStore:
    def __init__(self):
        self.parent_store:Dict[int,Document]={}
        
    def add_documents(self,parent_documents:List[Document],)->None:
        for parent_id,document in enumerate(parent_documents):
            self.parent_store[parent_id]=document
        
    def get_document(self,parent_id:int,)->Document:
        return self.parent_store[parent_id]