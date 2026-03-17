# main.py
from src.rag_pipeline import Rag
from dataset.test_set import test_set  # your test_set.py should have a list of dicts with "question" and "answer"

# Step 1: Initialize RAG
rag = Rag(path="dataset\TRI Q3 2025 Earnings Presentation_Final.pdf")

# Step 2: Read & chunk
full_text = rag.file_open()
chunks = rag.chunk(full_text)

# Step 3: Create embeddings & FAISS index
embeddings = rag.embed(chunks)
index = rag.vector_db(embeddings)

# Step 4: Prepare contexts for each test question
contexts = []
for item in test_set:
    faiss_results = rag.faiss_search(item["question"], index)
    bm25_results = rag.bm25_search(chunks, item["question"])
    context = rag.rrf_fusion_context(faiss_results, bm25_results, chunks)
    contexts.append(context)

# Step 5: Get model answers
model_answers = rag.ask_model([item["question"] for item in test_set], contexts)

# Step 6: Evaluate using LLM judge
judge_results = rag.llm_as_judge(test_set, model_answers, contexts)

# Step 7: Aggregate metrics
final_metrics = rag.evaluate(judge_results)

print("Final Metrics:", final_metrics)