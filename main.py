import argparse
import os
from pathlib import Path

import pymupdf
import numpy as np
from dotenv import load_dotenv
from groq import Groq
from sentence_transformers import SentenceTransformer

load_dotenv()

EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_LLM_MODEL = "openai/gpt-oss-120b"


def extract_text_from_pdf(pdf_path):
    """Extract text from every page of a PDF and retain page numbers."""
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    pages = []
    with pymupdf.open(pdf_path) as document:
        for page_number, page in enumerate(document, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append({"page": page_number, "text": text})

    if not pages:
        raise ValueError(
            "No extractable text was found. If this is a scanned PDF, run OCR first."
        )
    return pages


def chunk_pages(pages, chunk_size=700, overlap=120):
    """Split page text into overlapping word chunks."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Use chunk_size > overlap >= 0.")

    chunks = []
    step = chunk_size - overlap

    for page in pages:
        words = page["text"].split()
        for start in range(0, len(words), step):
            piece = " ".join(words[start:start + chunk_size]).strip()
            if piece:
                chunks.append({
                    "text": piece,
                    "page": page["page"]
                })
    return chunks


def create_embeddings(texts, model):
    """Convert text strings into normalized embedding vectors."""
    return model.encode(
        texts,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True
    )


def retrieve_chunks(question, chunks, chunk_embeddings, model, top_k=3):
    """Rank chunks using cosine similarity."""
    if not chunks:
        raise ValueError("There are no chunks to search.")
    if top_k < 1:
        raise ValueError("top_k must be at least 1.")

    query_embedding = model.encode(
        [question],
        convert_to_numpy=True,
        normalize_embeddings=True
    )[0]

    # Embeddings are normalized, so the dot product equals cosine similarity.
    scores = np.dot(chunk_embeddings, query_embedding)
    best_indices = np.argsort(scores)[::-1][:min(top_k, len(chunks))]

    results = []
    for index in best_indices:
        result = dict(chunks[int(index)])
        result["score"] = float(scores[int(index)])
        results.append(result)
    return results


def generate_answer(question, retrieved_chunks, api_key=None, model_name=None):
    """Use Groq to answer using only the retrieved PDF context."""
    api_key = api_key or os.getenv("GROQ_API_KEY")
    if not api_key:
        raise EnvironmentError(
            "GROQ_API_KEY is missing. Add it to a .env file or environment variable."
        )

    model_name = model_name or os.getenv("GROQ_MODEL", DEFAULT_LLM_MODEL)
    context = "\n\n".join(
        f"[PDF page {item['page']} | similarity {item['score']:.3f}]\n{item['text']}"
        for item in retrieved_chunks
    )

    prompt = f"""Answer the question using only the PDF context below.
If the context does not contain the answer, say:
"I couldn't find that information in the provided PDF."
Do not invent facts. Mention relevant page numbers when possible.

PDF CONTEXT:
{context}

QUESTION:
{question}

ANSWER:"""

    client = Groq(api_key=api_key)
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {
                "role": "system",
                "content": "You are a careful PDF question-answering assistant. Ground every answer in the supplied context."
            },
            {"role": "user", "content": prompt}
        ],
        temperature=0.2
    )
    return response.choices[0].message.content


def build_rag_pipeline(pdf_path, chunk_size=700, overlap=120):
    """Load PDF, split it, and create chunk embeddings."""
    print("1. Extracting PDF text...")
    pages = extract_text_from_pdf(pdf_path)
    print(f"   Extracted text from {len(pages)} page(s).")

    print("2. Splitting text into chunks...")
    chunks = chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    print(f"   Created {len(chunks)} chunk(s).")

    print("3. Loading embedding model...")
    embedding_model = SentenceTransformer(EMBEDDING_MODEL)

    print("4. Creating chunk embeddings...")
    embeddings = create_embeddings(
        [chunk["text"] for chunk in chunks],
        embedding_model
    )
    print(f"   Embedding matrix shape: {embeddings.shape}")

    return pages, chunks, embeddings, embedding_model


def answer_question(question, chunks, embeddings, embedding_model, top_k=3):
    retrieved = retrieve_chunks(
        question, chunks, embeddings, embedding_model, top_k=top_k
    )

    print("\nRetrieved chunks:")
    for rank, item in enumerate(retrieved, start=1):
        print(
            f"\n{rank}. Page {item['page']} | "
            f"cosine similarity: {item['score']:.4f}"
        )
        print(item["text"][:350] + ("..." if len(item["text"]) > 350 else ""))

    answer = generate_answer(question, retrieved)
    return answer, retrieved


def main():
    parser = argparse.ArgumentParser(
        description="Ask questions about a PDF using RAG and cosine similarity."
    )
    parser.add_argument(
        "--pdf", default="sample_data/sample_knowledge.pdf",
        help="Path to the PDF knowledge base."
    )
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--chunk-size", type=int, default=700)
    parser.add_argument("--overlap", type=int, default=120)
    args = parser.parse_args()

    _, chunks, embeddings, embedding_model = build_rag_pipeline(
        args.pdf, args.chunk_size, args.overlap
    )

    print("\nPDF RAG is ready. Type 'exit' to stop.")
    while True:
        question = input("\nAsk a question about the PDF: ").strip()
        if question.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not question:
            continue

        try:
            answer, _ = answer_question(
                question, chunks, embeddings, embedding_model, args.top_k
            )
            print("\nGenerated answer:\n")
            print(answer)
        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    main()
