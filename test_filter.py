from src.loader import PDFLoader
from src.metadata import MetadataProcessor
from src.splitters import DocumentSplitter
from src.filter import MetadataFilter

loader = PDFLoader()

documents = loader.load_documents()

documents = MetadataProcessor().process_documents(documents)

chunks = DocumentSplitter().split_documents(documents)

filtered = MetadataFilter().filter_by_paper(
    chunks,
    "BERT",
)

print(len(filtered))
paper_names = set()

for doc in chunks:
    paper_names.add(doc.metadata["paper_name"])

print(paper_names)