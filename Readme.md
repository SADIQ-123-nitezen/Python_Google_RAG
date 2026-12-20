# Gemini RAG Implementation using Python

## Project Overview

This project demonstrates a basic Retrieval-Augmented Generation (RAG) implementation using Google's Gemini API and Python.

The application generates embeddings for documents, compares them with user query embeddings, retrieves the most relevant documents, and generates answers using the retrieved context.

## Architecture

```text
              Knowledge Base
                    |
                    v
          Generate Document Embeddings
                    |
                    v
              Vector Storage
                    |
                    |
User Question ---> Query Embedding
                    |
                    v
             Similarity Search
                    |
                    v
            Retrieve Top-K Documents
                    |
                    v
             Context Construction
                    |
                    v
             Gemini LLM Generation
                    |
                    v
               Final Answer
```

## Technologies Used

- Python
- NumPy
- Google Gemini API
- Google GenAI SDK
- Vector Embeddings
- Cosine Similarity
- Retrieval-Augmented Generation (RAG)

## Features

1. Document embedding generation.
2. Query embedding generation.
3. Vector similarity calculation.
4. Top-K document retrieval.
5. Context-based answer generation.
6. Modular Python implementation.

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

Configure your Gemini API key using the `GEMINI_API_KEY` environment variable.

## Execution

Run the application:

```bash
python main.py
```

## Example Question

What is HTTP?

## Expected Result

The application retrieves relevant documents from the knowledge base and generates an answer using Gemini.

## Future Enhancements

- Integrate Snowflake as a document source.
- Store embeddings in a vector database.
- Implement document chunking.
- Support PDF and JSON ingestion.
- Implement batch embedding generation.
- Add metadata filtering.
- Implement persistent vector storage.

## Author

Python | Data Engineering | Generative AI | RAG
