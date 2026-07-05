from src.pipeline import ResearchPipeline

pipeline = ResearchPipeline()

answer = pipeline.ask("What is self attention?")

print(answer)