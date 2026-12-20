import numpy as np

from src.embeddings import (
    generate_document_embedding,
    generate_query_embedding
)


def cosine_similarity(vector_a, vector_b):

    denominator = (
        np.linalg.norm(vector_a) *
        np.linalg.norm(vector_b)
    )

    if denominator == 0:
        return 0.0

    return float(
        np.dot(vector_a, vector_b) / denominator
    )


def retrieve_documents(documents, question, top_k=2):

    # Generate document embeddings
    document_vectors = []

    for document in documents:
        vector = generate_document_embedding(document)
        document_vectors.append(vector)

    # Generate query embedding
    query_vector = generate_query_embedding(question)

    # Calculate similarity scores
    similarities = []

    for vector in document_vectors:

        score = cosine_similarity(
            query_vector,
            vector
        )

        similarities.append(score)

    # Rank documents based on similarity
    ranked_indices = np.argsort(similarities)[::-1]

    # Retrieve top K documents
    top_k = min(top_k, len(documents))

    retrieved_documents = [
        documents[index]
        for index in ranked_indices[:top_k]
    ]

    print("Similarity Scores:", similarities)

    return retrieved_documents