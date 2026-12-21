
import os
from dotenv import load_dotenv
from groq import Groq

# Load API key from .env
load_dotenv()

api_key = os.getenv("GROQ_API_KEY")

if not api_key:
    raise ValueError("GROQ_API_KEY not found in .env file")

# Connect to Groq
client = Groq(api_key=api_key)

# Send a test question
response = client.chat.completions.create(
    model="openai/gpt-oss-20b",
    messages=[
        {
            "role": "user",
            "content": "Explain RAG in simple words in 3 sentences."
        }
    ]
)

# Print the answer
print("\nGPT-OSS Response:\n")
print(response.choices[0].message.content)
