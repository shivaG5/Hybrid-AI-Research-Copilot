from datasets import Dataset
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from ragas import evaluate
from eval_data import evaluation_data
from dotenv import load_dotenv

load_dotenv()
from ragas.metrics import (
    answer_relevancy,
    faithfulness,
    context_precision,
    context_recall,
)
evaluator_llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    temperature=0,
)

evaluator_embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

from src.pipeline import ResearchPipeline

print("=" * 60)
print("Loading Pipeline...")
print("=" * 60)

pipeline = ResearchPipeline(load_existing_index=True)

questions = []
answers = []
contexts = []
ground_truths = []

print("=" * 60)
print("Generating Answers...")
print("=" * 60)

for sample in evaluation_data:

    question = sample["question"]
    ground_truth = sample["ground_truth"]

    result = pipeline.ask(question)

    questions.append(question)
    answers.append(result["answer"])
    contexts.append(result["contexts"])
    ground_truths.append(ground_truth)

dataset = Dataset.from_dict(
    {
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    }
)

print("=" * 60)
print("Running RAGAS Evaluation...")
print("=" * 60)

print(dataset)
print(dataset[0])
for i, sample in enumerate(dataset):
    print("=" * 60)
    print(f"Question {i+1}")
    print(sample["question"])
    print("\nRetrieved Contexts:")

    for j, ctx in enumerate(sample["contexts"], start=1):
        print(f"\nContext {j}")
        print(ctx[:300])

scores = evaluate(
    dataset=dataset,
    metrics=[
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall,
    ],
    llm=evaluator_llm,
    embeddings=evaluator_embeddings,
)


print("\n")
print("=" * 60)
print("RAGAS RESULTS")
print("=" * 60)
print(scores)