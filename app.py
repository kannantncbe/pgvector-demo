import os
import psycopg
import streamlit as st
from dotenv import load_dotenv
from pgvector.psycopg import register_vector
from sentence_transformers import SentenceTransformer

load_dotenv()


@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


def connect():
    conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
    register_vector(conn)
    return conn


def embed(text):
    return load_model().encode(text, normalize_embeddings=True)


st.title("Semantic Search with pgvector")

query = st.text_input("Search", placeholder="I forgot my login")
min_similarity = st.slider("Minimum similarity", 0.0, 1.0, 0.30, 0.05)

if query.strip():
    with connect() as conn:
        rows = conn.execute(
            """
            SELECT content, 1 - (embedding <=> %(q)s) AS similarity
            FROM demodocuments
            WHERE embedding <=> %(q)s < %(max_distance)s
            ORDER BY embedding <=> %(q)s
            LIMIT 5
            """,
            {"q": embed(query), "max_distance": 1 - min_similarity},
        ).fetchall()

    if not rows:
        st.info("No relevant results.")
    for content, similarity in rows:
        st.write(f"**{similarity:.3f}**  {content}")

with st.form("add", clear_on_submit=True):
    new_text = st.text_input("Add a document")
    if st.form_submit_button("Save") and new_text.strip():
        with connect() as conn:
            conn.execute(
                "INSERT INTO demodocuments (content, embedding) VALUES (%s, %s)",
                (new_text.strip(), embed(new_text.strip())),
            )
        st.success("Saved. Search again to include it.")