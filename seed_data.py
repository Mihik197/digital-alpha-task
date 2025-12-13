"""Populate the local Chroma vector store with curated city data."""
from __future__ import annotations

import os
import shutil
import textwrap
from pathlib import Path

from dotenv import load_dotenv
from langchain_core.documents import Document
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from src.city_data import city_data

PERSIST_DIR = Path(__file__).parent / "chroma_db"
COLLECTION_NAME = "travel_cities"


def _build_documents() -> list[Document]:
    """Convert the raw city data into LangChain Documents."""
    documents: list[Document] = []
    for city, raw_content in city_data.items():
        content = textwrap.dedent(raw_content).strip()
        documents.append(
            Document(
                page_content=content,
                metadata={"city": city.lower()},
            )
        )
    return documents


def _reset_vector_dir(path: Path) -> None:
    """Clear any previous Chroma persistence to avoid duplicate documents."""
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def main() -> None:
    load_dotenv()
    if not os.getenv("GOOGLE_API_KEY"):
        raise EnvironmentError("GOOGLE_API_KEY is not set; please add it to your environment.")

    _reset_vector_dir(PERSIST_DIR)

    embedding = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    documents = _build_documents()

    Chroma.from_documents(
        documents=documents,
        embedding=embedding,
        collection_name=COLLECTION_NAME,
        persist_directory=str(PERSIST_DIR),
    )
    print(f"Seeded {len(documents)} documents into '{PERSIST_DIR}' collection '{COLLECTION_NAME}'.")


if __name__ == "__main__":
    main()
