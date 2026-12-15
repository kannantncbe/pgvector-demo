import os
import psycopg
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()
model = SentenceTransformer("all-MiniLM-L6-v2")  # 384 dimensions

docs = [
    "How to reset your account password",
    "Steps to request annual leave from your manager",
    "The office Wi-Fi is not connecting on my laptop",
    "Submitting travel expense claims for reimbursement",
    "PostgreSQL backup and restore guide",
    "How to set up a Python virtual environment",
    "Lunch menu for the company cafeteria",
    "Reporting a suspicious phishing email",
    "Configuring VPN access for remote work",
    "Onboarding checklist for new employees",
]

embeddings = model.encode(docs, normalize_embeddings=True)

with psycopg.connect(os.environ["DATABASE_URL"]) as conn:
    register_vector(conn)
    for content, embedding in zip(docs, embeddings):
        conn.execute(
            """
            INSERT INTO demodocuments (content, embedding)
            SELECT %(content)s, %(embedding)s
            WHERE NOT EXISTS (
                SELECT 1 FROM demodocuments WHERE content = %(content)s
            )
            """,
            {"content": content, "embedding": embedding},
        )
    total = conn.execute("SELECT count(*) FROM demodocuments").fetchone()
    print("Rows in demodocuments:", total)