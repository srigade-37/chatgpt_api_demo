import os
import pandas as pd
from openai import OpenAI
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

def load_data(file_path):
    df = pd.read_excel(file_path)
    df['text'] = df.apply(lambda row: ' '.join(map(str, row.values)), axis=1)
    return df

def build_index(df):
    vectorizer = TfidfVectorizer()
    vectors = vectorizer.fit_transform(df['text'])
    return vectorizer, vectors

def retrieve(query, vectorizer, vectors, df, top_k=5):
    query_vec = vectorizer.transform([query])
    similarities = cosine_similarity(query_vec, vectors).flatten()
    top_indices = similarities.argsort()[-top_k:][::-1]
    return df.iloc[top_indices]

def generate_answer(context, query, client):
    context_text = "\n".join(context['text'].values)
    prompt = f"Here is some context:\n{context_text}\n\nQuestion: {query}\nAnswer:"
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )
    return response.choices[0].message.content

file_path = "sample_customer_support_cases.xlsx"
client = OpenAI()

df = load_data(file_path)
vectorizer, vectors = build_index(df)

query = "What issues did Walmart have with Cisco routers?"
context = retrieve(query, vectorizer, vectors, df, top_k=5)

answer = generate_answer(context, query, client)
print(answer)
