from langchain_community.document_loaders import PyPDFLoader
from pathlib import Path
from typing import List
from langchain_core.documents import Document

class PDFLoader: 
    def __init__(self, documents_dir: str = "documents") -> None:
        self.documents_dir = Path(documents_dir)
        
    def load_documents(self)->List[Document]:
            if not self.documents_dir.exists():
              raise FileNotFoundError(
                f"Directory '{self.documents_dir}'  does not exists."
            )
            pdf_files=sorted(self.documents_dir.glob("*.pdf"))
            if not pdf_files:
                raise ValueError(
                    f"No Pdf file found in '{self.documents_dir}'."
                )
            all_documents:List[Document]=[]
            print("="*60)
            print("Loading the file")
            print("="*60)
            for pdf_path in pdf_files:
                print(f"Loading: {pdf_path.name}")
                loader=PyPDFLoader(str(pdf_path))
                documents=loader.load()
                all_documents.extend(documents)
            print("="*60)
            print(f"Loaded {len(pdf_files)}PDF(s)")
            print(f"Total pages loaded: {len(all_documents)}")
            print("="*60)
            
            return all_documents