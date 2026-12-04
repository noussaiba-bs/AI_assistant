"""
Run once (and again whenever PDFs change) to (re)build the Pinecone
index from master_dataset/<Department>/*.pdf.

Usage:
    python -m ingestion.ingest                # ingest all departments
    python -m ingestion.ingest --dept RH FIN   # ingest just these departments
    python -m ingestion.ingest --recreate      # drop and recreate the index first

"""
import argparse
import sys

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pinecone import Pinecone, ServerlessSpec

import config
from graph_store import GraphStore
from ingestion.loader import load_department_pdfs


def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(model_name=config.EMBEDDING_MODEL_NAME)


def ensure_index(pc: Pinecone, recreate: bool = False) -> None:
    existing = {idx["name"] for idx in pc.list_indexes()}
    if config.PINECONE_INDEX_NAME in existing and recreate:
        print(f"Deleting existing index '{config.PINECONE_INDEX_NAME}'...")
        pc.delete_index(config.PINECONE_INDEX_NAME)
        existing.discard(config.PINECONE_INDEX_NAME)

    if config.PINECONE_INDEX_NAME not in existing:
        print(f"Creating index '{config.PINECONE_INDEX_NAME}'...")
        pc.create_index(
            name=config.PINECONE_INDEX_NAME,
            dimension=config.EMBEDDING_DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud=config.PINECONE_CLOUD, region=config.PINECONE_REGION),
        )


def ingest_department(
    dept: config.Department, embeddings: HuggingFaceEmbeddings, graph: GraphStore
) -> int:
    print(f"[{dept.code}] loading PDFs from {config.DATASET_ROOT}/{dept.folder} ...")
    docs = load_department_pdfs(config.DATASET_ROOT, dept.folder, dept.code)
    if not docs:
        print(f"[{dept.code}] no PDFs found, skipping.")
        return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=config.CHUNK_SEPARATORS,
    )
    chunks = splitter.split_documents(docs)
    print(f"[{dept.code}] {len(docs)} pages -> {len(chunks)} chunks")

    PineconeVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings,
        index_name=config.PINECONE_INDEX_NAME,
        namespace=dept.code,
    )
    graph.upsert_documents(chunks)
    print(f"[{dept.code}] upserted {len(chunks)} chunks into namespace '{dept.code}'.")
    return len(chunks)


def main() -> None:
    parser = argparse.ArgumentParser(description="Ingest circulaires PDFs into Pinecone.")
    parser.add_argument(
        "--dept", nargs="*", default=None,
        help="Department codes to ingest (default: all). E.g. --dept RH FIN",
    )
    parser.add_argument(
        "--recreate", action="store_true",
        help="Delete and recreate the Pinecone index before ingesting.",
    )
    args = parser.parse_args()

    if not config.PINECONE_API_KEY or not config.GROQ_API_KEY:
        sys.exit(
            "Missing PINECONE_API_KEY or GROQ_API_KEY. Copy .env.example to .env "
            "and fill in your keys before running ingestion."
        )

    departments = config.DEPARTMENTS
    if args.dept:
        wanted = {d.upper() for d in args.dept}
        departments = [d for d in config.DEPARTMENTS if d.code in wanted]
        missing = wanted - {d.code for d in departments}
        if missing:
            sys.exit(f"Unknown department code(s): {', '.join(missing)}")

    pc = Pinecone(api_key=config.PINECONE_API_KEY)
    ensure_index(pc, recreate=args.recreate)

    embeddings = get_embeddings()
    graph = GraphStore()
    graph.ensure_schema()
    total = 0
    for dept in departments:
        total += ingest_department(dept, embeddings, graph)

    print(f"\nDone. {total} chunks ingested across {len(departments)} department(s).")
    graph.close()


if __name__ == "__main__":
    main()
