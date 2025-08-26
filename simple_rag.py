import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv
from chromadb import Client
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

# -----------------------------
# Setup
# -----------------------------
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Hugging Face model for embeddings
embedding_model = SentenceTransformer("all-MiniLM-L6-v2")

# ChromaDB client
chroma_client = Client(Settings(
    persist_directory="chroma_store",  # folder to store db
    anonymized_telemetry=False
))

# Create or get a collection
collection = chroma_client.get_or_create_collection(name="customer_data")


# -----------------------------
# Functions
# -----------------------------
def load_data(file_path):
    df = pd.read_excel(file_path)
    df['text'] = df.apply(lambda row: ' '.join(map(str, row.values)), axis=1)
    return df


def build_index(df):
    # Create embeddings for all rows
    embeddings = embedding_model.encode(df['text'].tolist()).tolist()
    
    # Add to Chroma
    for i, (text, emb) in enumerate(zip(df['text'], embeddings)):
        collection.add(
            ids=[str(i)],
            embeddings=[emb],
            documents=[text]
        )
    return collection


def retrieve(query, collection, top_k=5):
    query_emb = embedding_model.encode([query]).tolist()
    results = collection.query(
        query_embeddings=query_emb,
        n_results=top_k
    )
    return results


def generate_answer(context, query, client):
    context_text = "\n".join(context["documents"][0])
    prompt = f"Here is some context:\n{context_text}\n\nQuestion: {query}\nAnswer:"
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content


# Main
file_path = "sample_customer_support_cases.xlsx"

df = load_data(file_path)
collection = build_index(df)

query = input("What do you want to analyze in this current dataset? ")
context = retrieve(query, collection, top_k=5)

answer = generate_answer(context, query, client)
print(answer)