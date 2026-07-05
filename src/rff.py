from collections import defaultdict
from typing import List
from langchain_core.documents import Document
class ReciprocalRankFusion:
    def __init__(self,k:int=60):
        self.k=k
        
    def fuse(self,ranked_lists:List[List[Document]])->List[Document]:
        scores=defaultdict(float)
        documents={}
        for ranked_list in ranked_lists:
            for rank,doc in enumerate(ranked_list):
                key=(
                    doc.metadata.get("document_id"),
                    doc.metadata.get("page"),
                    doc.page_content[:100],
                )
                documents[key]=doc
                scores[key]+=1/(self.k+rank+1)
        ranked=sorted(
            scores.items(),
            key=lambda x:x[1],
            reverse=True,
        )
        return [documents[key]for key,_ in ranked]
        
        