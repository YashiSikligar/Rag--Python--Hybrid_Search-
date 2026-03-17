# src/llm_gen.py
from openai import OpenAI
from dotenv import load_dotenv
import os
import httpx
import json

load_dotenv()

class LLMGen:
    def __init__(self):
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not found in environment")

        http_client = httpx.Client(trust_env=False)

        self.client = OpenAI(
            api_key=api_key,
            http_client=http_client
        )

    def generate(self, prompt, model="gpt-4o-mini", temperature=0.2):
        messages = [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": prompt}
        ]

        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature
        )

        # Access .content instead of ["content"]
        return response.choices[0].message.content

    def generate_json(self, prompt, model="gpt-4o-mini", temperature=0.2):
        messages = [
            {"role": "system", "content": "You are a strict evaluator."},
            {"role": "user", "content": prompt}
        ]

        response = self.client.chat.completions.create(
            model=model,
            messages=messages,
            temperature=temperature
        )

        try:
            return json.loads(response.choices[0].message.content)
        except:
            return None