
import gradio as gr
import sys
from pathlib import Path
from dotenv import load_dotenv
from google import genai

BASE_DIR = Path(__file__).resolve().parent
sys.path.append(str(BASE_DIR / "src"))

load_dotenv(BASE_DIR / ".env")

from retriever import PolicyRetriever

print("Loading PakPolicy AI...")

retriever = PolicyRetriever()
client = genai.Client()


def chatbot(message, history):

    results = retriever.search(message, top_k=5)

    if not results:
        return "I couldn't find relevant information in the indexed documents."

    context = ""

    for i, result in enumerate(results, start=1):
        context += f"""
SOURCE {i}
Document: {result['document_name']}
Page: {result['page_number']}
Content: {result['content']}
"""

    prompt = f"""
You are PakPolicy AI, an assistant specializing in
Pakistan's policies, constitutional rights, and education.

Answer using ONLY the provided document context.

RULES:
1. Never invent laws, statistics, or facts.
2. If information is insufficient, say so.
3. Explain in simple language.
4. Cite document names and page numbers.
5. Distinguish constitutional law from policy recommendations.

DOCUMENT CONTEXT:
{context}

USER QUESTION:
{message}

Provide a clear and structured answer.
"""

    response = client.models.generate_content(
        model="gemini-3.8-flash",
        contents=prompt
    )

    answer = response.text or "No answer was generated."

    # Add a separate source section
    sources = "\n\n### 📚 Retrieved Sources\n"

    seen = set()

    for result in results:
        source = (
            result["document_name"],
            result["page_number"]
        )

        if source not in seen:
            seen.add(source)

            sources += (
                f"- **{source[0]}** — Page {source[1]}\n"
            )

    return answer + sources


with gr.Blocks(
    theme=gr.themes.Soft(),
    title="PakPolicy AI"
) as demo:

    gr.Markdown(
        """
        # 🇵🇰 PakPolicy AI
        ### Pakistan's Policy & Rights Intelligence Assistant

        Your AI-powered assistant for exploring:
        - Pakistan's Constitution
        - Higher Education Policies
        - National Education Policies

        Ask questions and explore answers grounded in official documents.
        """
    )

    gr.ChatInterface(
        fn=chatbot,
        examples=[
            "What fundamental rights are protected by the Constitution of Pakistan?",
            "What are the objectives of higher education in Pakistan?",
            "What does the National Education Policy 2009 say about education quality?",
            "What does the Constitution say about equality before the law?"
        ],
        chatbot=gr.Chatbot(height=500)
    )

    gr.Markdown(
        """
        ---
        **Powered by:** Python | FAISS | Sentence Transformers | Gemini | Gradio

        *Always verify important legal information against the original documents.*
        """
    )


if __name__ == "__main__":
    demo.launch()
