from  typing import List
from langchain_core.documents import Document

class MetadataFilter:

    def filter_by_paper(
        self,
        documents,
        paper_name,
    ):

        return [
            doc
            for doc in documents
            if doc.metadata.get("paper_name", "").lower() == paper_name.lower()
        ]
