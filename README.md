# Semantic Search with pgvector

Search short documents by meaning, not just keywords.

**Stack:** Python, Streamlit, sentence-transformers (all-MiniLM-L6-v2),
PostgreSQL with pgvector (Neon)

## Features
- 384-dimension embeddings generated locally
- Cosine similarity search with an HNSW index
- Adjustable similarity threshold
- Add new documents from the web page

## Setup
1. `python -m venv venv`
2. `venv\Scripts\activate`
3. `pip install -r requirements.txt`
4. Copy `.env.example` to `.env` and add your connection string
5. Run `schema.sql` in the Neon SQL Editor
6. `python load_data.py`
7. `streamlit run app.py --server.address localhost`

## Screenshots

### Semantic search
![Search results](screens/Screen1.png)

![Search results](screens/Screen2.png)

![Search results](screens/Screen3.png)

![Search results](screens/Screen4.png)
