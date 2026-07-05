from langchain_huggingface import HuggingFaceEmbeddings

class embeddingmodel:
    """
    creates and manage the embedding model
    """
    def  __init__(
        self,
        model_name:str="BAAI/bge-small-en-v1.5"
    )->None:
        self.embedding_model=HuggingFaceEmbeddings(
            model_name=model_name,
            model_kwargs={
                "device":"cpu"
            },
            encode_kwargs={
                "normalize_embeddings":True
            }
        )
    def get_embeddings(self)->HuggingFaceEmbeddings:
        """Returns the initalized embedding model."""
        return self.embedding_model
    