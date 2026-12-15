import os
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()
model = SentenceTransformer("all-MiniLM-L6-v2")

MIN_SIMILARITY = 0.30

with psycopg.connect(os.environ["DATABASE_URL"], autocommit=True) as conn:
    register_vector(conn)
    while True:
        query = input("\nSearch (blank to quit): ").strip()
        if not query:
            break
        embedding = model.encode(query, normalize_embeddings=True)
        rows = conn.execute(
            """
            SELECT content, 1 - (embedding <=> %(q)s) AS similarity
            FROM demodocuments
            WHERE embedding <=> %(q)s < %(max_distance)s
            ORDER BY embedding <=> %(q)s
            LIMIT 3
            """,
            {"q": embedding, "max_distance": 1 - MIN_SIMILARITY},
        ).fetchall()
        if not rows:
            print("No relevant results.")
        for content, similarity in rows:
            print(f"{similarity:.3f}  {content}")