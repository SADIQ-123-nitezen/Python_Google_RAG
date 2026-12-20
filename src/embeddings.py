import numpy as np

from google.genai import types
from src.config import (
    client,
    EMBEDDING_MODEL,
    OUTPUT_DIMENSIONALITY
)


def generate_document_embedding(document):

    content = (
        f"title: {document['title']} | "
        f"text: {document['text']}"
    )

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=content,
        config=types.EmbedContentConfig(
            output_dimensionality=OUTPUT_DIMENSIONALITY
        )
    )

    return np.array(
        response.embeddings[0].values,
        dtype=np.float32
    )


def generate_query_embedding(question):

    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=(
            f"task: question answering | query: {question}"
        ),
        config=types.EmbedContentConfig(
            output_dimensionality=OUTPUT_DIMENSIONALITY
        )
    )

    return np.array(
        response.embeddings[0].values,
        dtype=np.float32
    )