from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
class MultiQueryGenerator:
    
    def __init__(self):
        self.llm=ChatOllama(
            model="qwen2.5:7b",
            temperature=0,
        )
        self.prompt=ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    """Generate 3 different search queries for the user's question.
                    Return only the quries.
                    one query per line.
                    No numbering.
                    No explanation.
                    """
                ),
                ("human","{question}")
            ]
        )
    
    def generate(self,question:str)->list[str]:
        chain=self.prompt|self.llm
        response=chain.invoke(
            {
                "question":question
            }
        )
        queries=[
            q.strip()
            for q in response.content.split("\n")
            if q.strip()
        ]
        return queries