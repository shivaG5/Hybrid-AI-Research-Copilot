# imports
from src.loader import PDFLoader
from src.metadata import MetadataProcessor
from src.splitters import DocumentSplitter
from src.embeddings import embeddingmodel
from src.vector_store import VectorStore
from src.bm25 import BM25RetrieverManager
from src.Hybridretriever import HybridRetriever
from src.Chain import ResearchChain
from src.query_rewriter import QueryRewriter
from src.multiquery import MultiQueryGenerator
from src.rff import ReciprocalRankFusion


class ResearchPipeline:
    

    def __init__(self, load_existing_index: bool = True):

        print("Initializing AI Research Copilot...")

        loader = PDFLoader()
        documents = loader.load_documents()

        processor = MetadataProcessor()
        documents = processor.process_documents(documents)

        splitter = DocumentSplitter()
        self.chunks = splitter.split_documents(documents)

        self.embedding_model = embeddingmodel()
        self.embeddings = self.embedding_model.get_embeddings()

        self.vectorstore = VectorStore(self.embeddings)

        if load_existing_index and self.vectorstore.vectorstore_exists():
            print("Loading existing FAISS index...")
            self.faiss_db = self.vectorstore.load_vectorstore()

        else:
            print("Creating new FAISS index...")
            self.faiss_db = self.vectorstore.create_vectorstore(self.chunks)
            self.vectorstore.save_vectorstore(self.faiss_db)

        bm25_manager = BM25RetrieverManager(k=4)
        self.bm25 = bm25_manager.create_retriever(self.chunks)

        self.hybrid = HybridRetriever(
            faiss_db=self.faiss_db,
            bm25=self.bm25,
            k=8,
        )

        self.chain = ResearchChain()
        self.rewriter = QueryRewriter()
        self.multi_query = MultiQueryGenerator()
        self.rrf = ReciprocalRankFusion()

        print("Pipeline Ready!")

    def ask(self, question: str)->str:
        rewritten_query = self.rewriter.rewrite(question)

        queries = self.multi_query.generate(rewritten_query)

        retrieved_lists = []

        for query in queries:
            docs = self.hybrid.retriever(query)
            retrieved_lists.append(docs)

        results = self.rrf.fuse(retrieved_lists)

        context = "\n\n".join(
            [doc.page_content for doc in results]
        )

        response = self.chain.invoke(
            context=context,
            question=question,
        )
        return {
         "answer": response.content,
         "contexts": [doc.page_content for doc in results],
        }


    print("Pipeline Ready!")


if __name__ == "__main__":
    pipeline = ResearchPipeline()

    while True:
        question = input("Ask a question (or type 'exit'): ")

        if question.lower() == "exit":
            print("Goodbye!")
            break

        result = pipeline.ask(question)

        print("\nAnswer:")
        print(result["answer"])

        print("\nRetrieved Contexts:")
        for i, ctx in enumerate(result["contexts"][:3], start=1):
            print(f"\nContext {i}")
            print(ctx[:300])
