import json
from pathlib import Path
import chromadb
import ollama

BASE_DIR=Path(r"C:\Users\Henishma\Computer_vision\agent\learn\RAG")

INPUT_PATH = BASE_DIR / "extracted" / "embeddings.json"
DB_PATH = BASE_DIR / "vector_db"

# Model configuration
EMBEDDING_MODEL = "nomic-embed-text"

COLLECTION_NAME= "insurance_documents"

TOP_K=3

client=chromadb.PersistentClient(
    path=str(DB_PATH)
    )

collection=client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata={"hnsw:space":"cosine"}
)

def store_embeddings(embeddings):
    ids=[]
    vectors=[]
    documents=[]
    metadatas=[]

    for item in embeddings:
        ids.append(str(item["chunk_id"]))
        vectors.append(item["embedding"])
        documents.append(item["text"])
        metadatas.append({
            "chunk_id":item["chunk_id"],
            "page_number":item["page_number"]
        })
    print("Storing embeddings in ChromaDB")

    collection.upsert(
        ids=ids,
        embeddings=vectors,
        documents=documents,
        metadatas=metadatas
    )

    print("Storage completed")
    print(f"Total records in database: {collection.count()}")

def search_documents(question):
    print("\nGenerating query embeddings")

    response=ollama.embed(
        model=EMBEDDING_MODEL,
        input=f"search_query: {question}"
    )
    print(f"Print question response :{response}")
    
    query_vector=response.embeddings[0]

    print(f"Query vector: {query_vector}")

    print("Searching for relevant chunks...")

    results=collection.query(
        query_embeddings=[query_vector],
        n_results=min(TOP_K,collection.count()),
        include=["documents","metadatas","distances"]
    )

    print(f"Results from question : {results}")

    retrieved_chunks=[]

    for i in range(len(results["documents"][0])):
        chunk={
            "text":results["documents"][0][i],
            "page_number":results["metadatas"][0][i]["page_number"],
            "distance":results["distances"][0][i]
        }
        retrieved_chunks.append(chunk)
    return retrieved_chunks

def main():
    if not INPUT_PATH.exists():
        print("embeddings.json not found")
        return
    with open(INPUT_PATH, "r",encoding="utf-8") as file:
        embeddings=json.load(file)

    if not embeddings:
        print("No embeddings found!")
        return

    print(f"Loaded {len(embeddings)} embeddings")

    store_embeddings(embeddings)

     # Interactive search
    while True:

        question = input("\nAsk a question (or type exit): ")

        if question.lower().strip() == "exit":
            print("Search ended!")
            break

        if not question.strip():
            continue

        results = search_documents(question)

        print("\nRelevant results:")

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")
            print(f"Page: {result['page_number']}")
            print(f"Distance: {result['distance']:.4f}")
            print(f"Text: {result['text']}")


if __name__ == "__main__":
    main()

