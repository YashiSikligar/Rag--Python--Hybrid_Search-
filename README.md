## RAG System with Hybrid Search
A retrieval-augmented generation (RAG) system with hybrid search and LLM-as-judge evaluation, built to benchmark answer quality over PDF documents.

## Overview
This project implements a full RAG pipeline — from PDF ingestion to answer evaluation — using semantic chunking, hybrid retrieval (FAISS + BM25), and an LLM judge that scores generated answers on faithfulness and relevance.

## Key Features

- Semantic chunking — Chunk boundaries are determined by cosine similarity 
- Hybrid retrieval — Combines dense vector search (FAISS) and sparse keyword search (BM25) 
- Reciprocal Rank Fusion (RRF) — Merges FAISS and BM25 result lists into a single ranked context without needing score calibration between the two systems.
- LLM-as-judge evaluation — Uses a second, isolated LLM call to score generated answers on faithfulness and relevance.
- Zero-hallucination prompting — The generation prompt instructs the model to answer using only the retrieved context, making faithfulness scores a meaningful signal.

## Tech Stack
- Python 3.11
- FAISS (vector similarity search)
- Sentence Transformers (all-MiniLM-L6-v2)
- BM25 (rank-bm25)
- OpenAI API
- Hugging Face Tokenizers
- NumPy

## How It Works
- Documents are loaded and chunked into semantically meaningful sections
- Each chunk is embedded and indexed in FAISS
- At query time, both semantic (FAISS) and lexical (BM25) retrieval are performed
- Results are merged using Reciprocal Rank Fusion
- The top-ranked chunks are passed to the LLM as context
- Answers are evaluated using an LLM judge for faithfulness and relevance

## Evaluation Metrics
Evaluation is performed by gpt-4o-mini acting as a judge, rating each answer between 0 and 1 on two axes:

- Faithfulness — Is the answer grounded in the retrieved context, with no hallucination?
- Answer relevance — Does the answer directly address the question asked?
