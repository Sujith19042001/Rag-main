# RAG Financial Chatbot 💰

## Overview
This project is a Retrieval-Augmented Generation (RAG) system that answers questions from financial documents like income statements, balance sheets, and cash flow reports.

## Features
- Ask questions from financial data
- Context-aware answers using LLM
- Vector search using FAISS
- Handles real financial datasets

## Tech Stack
- Python
- LangChain
- FAISS
- Streamlit
- OpenAI API

## Architecture
1. Load financial documents
2. Split into chunks
3. Generate embeddings
4. Store in FAISS vector DB
5. Retrieve relevant chunks
6. Pass context to LLM
7. Generate accurate answer

## Sample Questions
- Net income in 2024?
- Cash flow change?
- Gross margin?

## Run Locally
```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
