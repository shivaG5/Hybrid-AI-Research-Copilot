from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from src.prompt import SYSTEM_PROMPT

class ResearchChain:
    def __init__(self):
        self.llm=ChatOllama(
            model="qwen2.5:7b",
            temperature=0
        )
        self.prompt=ChatPromptTemplate.from_messages(
            [
              ("system",SYSTEM_PROMPT),
              ("human",
               "Context:\n{context}\n\nQuestion:\n{question}")
            ]
        )
    
    def invoke(self,context:str,question:str):
        chain=self.prompt|self.llm
        return chain.invoke(
            {
                "context":context,
                "question":question
            }
        )