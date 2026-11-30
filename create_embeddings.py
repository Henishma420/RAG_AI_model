import json
from pathlib import Path
import ollama

BASE_DIR = Path(r"C:\Users\Henishma\Computer_vision\agent\learn\RAG")
INPUT_PATH = BASE_DIR / "extracted" / "chunks.json"
OUTPUT_PATH = BASE_DIR / "extracted" / "embeddings.json"
EMBEDDING_MODEL="nomic-embed-text"
BATCH_SIZE=16


def generate_embeddings(chunks):
    all_embeddings=[]
    for start in range(0, len(chunks),BATCH_SIZE):
        batch=chunks[start:start+BATCH_SIZE]
        texts=[
            f"search_documents: {chunk['text']}"
            for chunk in batch
        ]
        print(
            f"Generating embeddings for chunks "
            f"{start+1} to {start+len(batch)}..."
            )
        response=ollama.embed(
            model=EMBEDDING_MODEL,
            input=texts
        )
        for chunk,vector in zip(batch,response.embeddings):
            embedding_data={
                "chunk_id":chunk["chunk_id"],
                "page_number":chunk["page_number"],
                "text":chunk["text"],
                "embedding": vector
            }

            all_embeddings.append(embedding_data)

    return all_embeddings

def main():
    with open(INPUT_PATH,"r",encoding="utf-8") as file:
        chunks=json.load(file)

    print(f"Total chunks loaded: {len(chunks)}")

    for chunk in chunks[:5]:
       print(f"Chunk ID: {chunk['chunk_id']}")
       
    if not chunks:
        print("No chunks found")
        return

    print(f"Total chunks: {len(chunks)}")

    embeddings=generate_embeddings(chunks)

    with open(OUTPUT_PATH,"w", encoding="utf-8") as file:
        json.dump(
            embeddings,
            file,
            indent=4,
            ensure_ascii=False
        )

    print("\nEmbedding generation completed!")

    print(f"Total embeddings: {len(embeddings)}")
    print(f"Saved to: {OUTPUT_PATH}")

    # Display first vector information
    if embeddings:
        first_vector = embeddings[0]["embedding"]

        print("\nFirst embedding:")
        print(f"Vector dimensions: {len(first_vector)}")
        print(f"First 10 values: {first_vector[:10]}")


if __name__ == "__main__":
    main()



                        