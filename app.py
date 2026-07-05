# from src.loader import PDFLoader
# from src.metadata import MetadataProcessor
# from src.splitters import DocumentSplitter
# from src.embeddings import embeddingmodel
# from src.vector_store import VectorStore
# from src.bm25 import BM25RetrieverManager
# from src.Hybridretriever import HybridRetriever
# from src.Chain import ResearchChain
# from src.query_rewriter import QueryRewriter
# from src.multiquery import MultiQueryGenerator
# from src.rff import ReciprocalRankFusion
# from src.memory import ConversationMemory

# print("Loading documents...")
# loader=PDFLoader()
# documents=loader.load_documents()
# processor=MetadataProcessor()
# documents=processor.process_documents(documents)
# splitter=DocumentSplitter()
# chunks=splitter.split_documents(documents)
# embeddingmodel=embeddingmodel()
# embeddings=embeddingmodel.get_embeddings()
# vectorstore=VectorStore(embeddings)
# memory=ConversationMemory()


# # faiss_db=vectorstore.create_vectorstore(chunks)
# if vectorstore.vectorstore_exists():
#     print("Loading existing FAISS index")
#     faiss_db=vectorstore.load_vectorstore()
# else:
#     print("Creating new FAISS index")
#     faiss_db=vectorstore.create_vectorstore(chunks)
#     vectorstore.save_vectorstore(faiss_db)
# bm25_manager=BM25RetrieverManager(k=4)
# bm25=bm25_manager.create_retriever(chunks)
# hybrid=HybridRetriever(
#     faiss_db=faiss_db,
#     bm25=bm25,
#     k=4,
# )
# chain=ResearchChain()
# rewriter=QueryRewriter()
# multi_query=MultiQueryGenerator()
# rrf=ReciprocalRankFusion()

# print("\nResearch Copilot Ready!\n")
# while True:
#     question=input("Question (type 'exit' to quit):")
#     if question.lower()=="exit":
#         break
   
#     rewritten_query=rewriter.rewrite(question)#1
#     print(f"\nRewritten query: {rewritten_query}\n")
#     queries=multi_query.generate(rewritten_query)
#     memory.add_user_message(question)
#     #results=hybrid.retriever(rewritten_query)#2
    
   
#     print("\n Generated queries \n")
#     for query in queries:
#         print(query)
#     retrieved_lists=[]
#     for query in queries:
#         docs=hybrid.retriever(query)
#         retrieved_lists.append(docs)
        
#     print(type(retrieved_lists))
#     print(type(retrieved_lists[0]))
#     print(type(retrieved_lists[0][0]))
        
#     results=rrf.fuse(retrieved_lists)
    
#     context="\n\n".join(
#         [doc.page_content for doc in results]
#     )
#     response=chain.invoke(
#         context=context,
#         question=question,
#     )
#     print("\nAnswer:\n")
#     print(response.content)
#     memory.add_ai_message(response.content)
#     print("\n"+"="*80+"\n")

from src.pipeline import ResearchPipeline

pipeline = ResearchPipeline()

print("\nAI Research Copilot Ready!\n")

while True:

    question = input("Question (type 'exit' to quit): ")

    if question.lower() == "exit":
        break

    result = pipeline.ask(question)

    print("\nAnswer:\n")

    print(result["answer"])

    print("\n" + "=" * 80 + "\n")