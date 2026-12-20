from src.config import client, GENERATION_MODEL


def generate_answer(question, retrieved_documents):

    # Construct context from retrieved documents
    context = "\n\n".join(
        [
            f"Title: {doc['title']}\n"
            f"Content: {doc['text']}"
            for doc in retrieved_documents
        ]
    )

    # Construct prompt
    prompt = f"""
    You are a helpful AI assistant.

    Answer the user's question using ONLY the
    information provided in the context.

    If the answer is not available in the context,
    say that you do not have enough information.

    Context:
    {context}

    Question:
    {question}

    Answer:
    """

    # Generate response
    response = client.models.generate_content(
        model=GENERATION_MODEL,
        contents=prompt
    )

    return response.text