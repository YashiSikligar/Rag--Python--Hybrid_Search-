# src/rag_pipeline.py
import pymupdf
from nltk.tokenize import sent_tokenize, word_tokenize
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi
import faiss
import json
from src.llm_gen import LLMGen

# Initialize LLM once
llm = LLMGen()

class Rag:
    def __init__(self, path, threshold=0.8, model_name='all-MiniLM-L6-v2', sent_per_chunk=10):
        self.path = path
        self.threshold = threshold
        self.model = SentenceTransformer(model_name)
        self.sent_per_chunk = sent_per_chunk

    def file_open(self):
        doc = pymupdf.open(self.path)
        text = ''.join([page.get_text() for page in doc])
        return text

    def chunk(self, full_text):
        sentence_tokens = sent_tokenize(full_text)
        sentence_embeddings = self.model.encode(sentence_tokens)
        chunks, finalized_chunks = [], []

        for i in range(len(sentence_embeddings)-1):
            chunks.append(sentence_tokens[i])
            sim = cosine_similarity(
                sentence_embeddings[i].reshape(1, -1),
                sentence_embeddings[i+1].reshape(1, -1)
            )[0][0]
            if sim <= self.threshold or len(chunks) >= self.sent_per_chunk:
                finalized_chunks.append(" ".join(chunks.copy()))
                chunks.clear()

        chunks.append(sentence_tokens[-1])
        finalized_chunks.append(" ".join(chunks))
        return finalized_chunks

    def embed(self, text: list):
        return self.model.encode(text, normalize_embeddings=True)

    def vector_db(self, embeddings):
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatIP(dimension)
        index.add(embeddings)
        return index

    def faiss_search(self, question, index, top_k=5):
        q_emb = self.model.encode([question], normalize_embeddings=True)
        distances, indices = index.search(q_emb, top_k)
        return [{"index": i, "rank": r+1} for r, i in enumerate(indices[0])]

    def bm25_search(self, chunks, question, top_n=5):
        tokenized_chunks = [word_tokenize(c.lower()) for c in chunks]
        bm25 = BM25Okapi(tokenized_chunks)
        tokenized_query = word_tokenize(question.lower())
        scores = bm25.get_scores(tokenized_query)
        top_chunks = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_n]
        return [{"index": idx, "score": score, "rank": rank, "chunk": chunks[idx]} 
                for rank, (idx, score) in enumerate(top_chunks, start=1)]

    def rrf_fusion_context(self, faiss_results, bm25_results, chunks, k=60, top_k=5):
        scores = {}
        for r in faiss_results + bm25_results:
            idx, rank = r["index"], r["rank"]
            scores[idx] = scores.get(idx, 0) + 1 / (k + rank)
        fused = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        top_indices = [idx for idx, _ in fused]
        return "\n\n".join(chunks[idx] for idx in top_indices)

    # Generate answers using LLM
    def ask_model(self, list_questions, contexts):
        answers = []
        for i, question in enumerate(list_questions):
            context = contexts[i]
            prompt = f"Answer using ONLY the context below:\nContext:\n{context}\nQuestion:\n{question}"
            answer = llm.generate(prompt, temperature=0.2)
            answers.append(answer)
        return answers

    # Judge model answers using LLM
    def llm_as_judge(self, test_set, model_answers, contexts):
        description_of_parameters = {
            "faithfulness": "Rate between 0 and 1. Measures if the model answer is grounded ONLY in the provided context and does not hallucinate.",
            "answer_relevance": "Rate between 0 and 1. Measures how well the model answer addresses the question asked."
        }
        results = []
        for i, item in enumerate(test_set):
            question, ground_truth, model_answer, context = item["question"], item["answer"], model_answers[i], contexts[i]
            prompt = f"""
You are an expert evaluator for RAG systems.

Faithfulness:
{description_of_parameters['faithfulness']}

Answer Relevance:
{description_of_parameters['answer_relevance']}

Return ONLY JSON.

Question: {question}
Ground Truth: {ground_truth}
Context: {context}
Model Answer: {model_answer}

Output:
{{"faithfulness": float, "answer_relevance": float}}
"""
            scores = llm.generate_json(prompt, temperature=0)
            results.append({"question": question, "scores": scores})
        return results

    def evaluate(self, judge_results):
        faithfulness_scores = [r["scores"]["faithfulness"] for r in judge_results if r["scores"]]
        answer_relevance_scores = [r["scores"]["answer_relevance"] for r in judge_results if r["scores"]]
        return {
            "faithfulness_avg": sum(faithfulness_scores)/len(faithfulness_scores) if faithfulness_scores else 0,
            "answer_relevance_avg": sum(answer_relevance_scores)/len(answer_relevance_scores) if answer_relevance_scores else 0
        }