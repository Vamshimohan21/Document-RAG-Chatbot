# Chat with your PDF

Upload a PDF and ask questions about it. Answers are grounded in the document and cite page numbers.

## Tech stack
Python, LangChain, OpenAI (embeddings + chat), FAISS, Streamlit

## Run locally
1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` and add your OpenAI API key
3. `streamlit run app.py`

## How it works
1. The PDF is split into overlapping text chunks.
2. Each chunk is converted to an embedding and stored in a FAISS vector index.
3. A question is matched to the most similar chunks.
4. The LLM answers using only those chunks.
