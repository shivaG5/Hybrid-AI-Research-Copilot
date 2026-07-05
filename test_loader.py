from src.loader import PDFLoader
from src.metadata import MetadataProcessor
from src.splitters import DocumentSplitter
from src.embeddings import embeddingmodel
from src.vector_store import VectorStore
from src.bm25 import BM25RetrieverManager
from src.Hybridretriever import HybridRetriever
from src.Chain import ResearchChain

loader=PDFLoader()
documents=loader.load_documents()
processor=MetadataProcessor()
documents=processor.process_documents(documents)
splitter=DocumentSplitter()
chunks=splitter.split_documents(documents)
embedding_model=embeddingmodel()
embeddings=embedding_model.get_embeddings()
vector=embeddings.embed_query("What is attention?")
print(f"Embedding Dimension: {len(vector)}")
vector_db=VectorStore(embeddings)
faiss_db=vector_db.create_vectorstore(chunks)
vector_db.save_vectorstore(faiss_db)

bm25_manager=BM25RetrieverManager(k=4)
bm25=bm25_manager.create_retriever(chunks)
results=bm25.invoke("What is self Attention?")
# print("\nBM25 Results:\n")
# print(results[0].page_content[:400])

hybrid=HybridRetriever(
    faiss_bd=faiss_db,
    bm25=bm25,
    k=4,
)
results=hybrid.retriever(
    "Explain self attention"
)
print("\n Hybrid Results\n")
for i,doc in enumerate(results,start=1):
    print(f"\nResult {i}")
    print("-"*40)
    print(doc.metadata["paper_name"])
    print(doc.page_content[:300])
    
question="Explain self attention"
results=hybrid.retrieve(question)
context="\n\n".join(
    [doc.page_content for doc in results]
)
chain=ResearchChain()
response=chain.invoke(
    context=context,
    question=question
)
print("\nAnswers\n")
print(response.content)