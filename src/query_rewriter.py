from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
class QueryRewriter:
    def __init__(self):
        self.llm=ChatOllama(
            model="qwen2.5:7b",
            temperature=0,
        )
        self.prompt=ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """Rewrite the  user's query to improve document retrieval.
                    Return only the rewritten query.
                    Do not answer the question.
                    """
                ),
                ("human","{question}")
            ]
        )
    def rewrite(self,question:str)->str:
        chain=self.prompt|self.llm
        response=chain.invoke(
            {
                "question":question
            }
        )
        return response.content.strip()