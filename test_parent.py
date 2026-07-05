from src.loader import PDFLoader
from src.metadata import MetadataProcessor
from src.parent_splitter import ParentDocumentSplitter
from src.parent_store import ParentDocumentStore
from src.embeddings import embeddingmodel
from src.vector_store import VectorStore
from src.parent_retriever import ParentRetriever
loader=PDFLoader()
documents=loader.load_documents()
processor=MetadataProcessor()
documents=processor.process_documents(documents)
splitter=ParentDocumentSplitter()
parents,children=splitter.split_document(documents)
store=ParentDocumentStore()
store.add_documents(parents)

embedding_model=embeddingmodel()
embeddings=embedding_model.get_embeddings()
vector_store=VectorStore(embeddings)
faiss_db=vector_store.create_vectorstore(children)
retriever=ParentRetriever(
    vectorestore=faiss_db,
    parent_store=store,
)
results=retriever.retriever(
    "What is self attention?"
)
print("="*60)
for i,doc in enumerate(results,start=1):
    print(f"\n Parent {i}\n")
    print(doc.metadata["paper_name"])
    print(doc.page_content[:500])

# parent=store.get_document(0)
# print("\nParent Document:\n")
# print(parent.page_content[:500])
# print(f"Parents: ,{len(parents)}")
# print(f"children: ,{len(children)}")
# print()
# print(children[0].metadata)