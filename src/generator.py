
import os
from pathlib import Path
from dotenv import load_dotenv
from google import genai

from retriever import PolicyRetriever

# Load environment variables
BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")

# Initialize Gemini
client = genai.Client()

# Initialize document retriever
retriever = PolicyRetriever()


def generate_answer(question):

    # Retrieve relevant policy information
    results = retriever.search(question, top_k=5)

    if not results:
        return "I could not find relevant information in the policy documents."

    # Prepare context from retrieved documents
    context = ""

    for i, result in enumerate(results, start=1):
        context += f"""
SOURCE {i}
Document: {result['document_name']}
Page: {result['page_number']}

Content:
{result['content']}
----------------------------------------
"""

    # Create the prompt
    prompt = f"""
You are PakPolicy AI, an assistant specializing in
Pakistan's policies, constitutional rights, and education system.

Answer the user's question using ONLY the provided context.

RULES:
1. Do not invent laws, policies, facts, or statistics.
2. If the context does not contain the answer, clearly say so.
3. Explain the answer in simple, understandable language.
4. Include source document names and page numbers.
5. Distinguish between constitutional provisions and policy recommendations.
6. Do not present outdated information as current law.

RETRIEVED CONTEXT:
{context}

USER QUESTION:
{question}

Write a clear, structured answer with source citations.
"""

    # Generate answer using Gemini
    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    return response.text


def main():

    print("\n" + "=" * 60)
    print("PAKPOLICY AI - RAG CHATBOT")
    print("=" * 60)

    print("\nAsk questions about Pakistani policies.")
    print("Type 'exit' to quit.")

    while True:

        question = input("\nYour question: ").strip()

        if question.lower() == "exit":
            print("\nGoodbye!")
            break

        if not question:
            continue

        print("\nGenerating answer...\n")

        try:
            answer = generate_answer(question)

            print("=" * 60)
            print("PAKPOLICY AI RESPONSE")
            print("=" * 60)
            print(answer)
            print("=" * 60)

        except Exception as error:
            print("\nError:", error)


if __name__ == "__main__":
    main()
