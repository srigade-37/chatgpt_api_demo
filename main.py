import os
import pandas as pd
from openai import OpenAI
from dotenv import load_dotenv

# Load API key
load_dotenv()
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# Read Excel file
df = pd.read_excel("sample_customer_support_cases.xlsx")

# Convert dataframe to string for GPT
data_text = df.to_string(index=False)

# Ask user what they want analyzed
query = input("What do you want to analyze in the data? ")

# Send full dataset + user query to GPT
response = client.chat.completions.create(
    model="gpt-4o-mini",
    messages=[
        {"role": "system", "content": "You are a data analyst who analyzes and summarizes the data."},
        {"role": "user", "content": f"Here is the dataset:\n\n{data_text}\n\nNow, {query}"}
    ],
    temperature=0.3
)

print(response.choices[0].message.content)



