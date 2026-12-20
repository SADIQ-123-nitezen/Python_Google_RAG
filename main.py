from src.knowledge_base import documents
from src.retrieval import retrieve_documents
from src.generator import generate_answer


def main():

    # User question
    question = "What is HTTP?"

    print("\nUser Question:", question)

    # Retrieve relevant documents
    retrieved_documents = retrieve_documents(
        documents=documents,
        question=question,
        top_k=2
    )

    print("\nRetrieved Documents:")

    for document in retrieved_documents:
        print(document["title"])

    # Generate final answer
    answer = generate_answer(
        question,
        retrieved_documents
    )

    print("\nGenerated Answer:")
    print(answer)


if __name__ == "__main__":
    main()