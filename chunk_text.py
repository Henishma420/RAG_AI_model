import json
import re
from pathlib import Path

BASE_DIR = Path(r"C:\Users\Henishma\Computer_vision\agent\learn\RAG")

# Input and output files
INPUT_PATH = BASE_DIR / "extracted" / "extracted_text.txt"
OUTPUT_PATH = BASE_DIR / "extracted" / "chunks.json"

CHUNK_SIZE=1000
CHUNK_OVERLAP=150

def split_into_chunks(text,chunk_size,overlap):
    chunks=[]
    if overlap>=chunk_size:
        raise ValueError("Overlap must be smaller than chunk size")
    start=0
    text_length=len(text)
    while start<text_length:
        end=min(start+chunk_size,text_length)
        chunk=text[start:end].strip()

        if chunk:
            chunks.append(chunk)
        if end == text_length:
            break

        start=end-overlap

    return chunks

def extract_page_sections(text):
    pattern=r"--- PAGE (\d+) ---\s*(.*?)(?=\n--- PAGE \d+ ---|\Z)"
    pages=re.findall(pattern,text,re.DOTALL)
    if not pages:
        return [(1,text)]
    return [
        {int(page_number), page_text.strip()}
        for page_number, page_text in pages
    ]

def process_document(text):
    pages=extract_page_sections(text)
    all_chunks=[]
    chunk_id=1
    for page_number,page_text in pages:
        page_chunks=split_into_chunks(
            page_text,
            CHUNK_SIZE,
            CHUNK_OVERLAP
        )

        for chunk in page_chunks:
            chunk_data={
                "chunk_id":chunk_id,
                "page_number":page_number,
                "text":chunk
                }
            all_chunks.append(chunk_data)
            chunk_id+=1
    return all_chunks

def main():
    text=INPUT_PATH.read_text(encoding="utf-8")
    chunks=process_document(text)
    OUTPUT_PATH.write_text(
        json.dumps(chunks,indent=4,ensure_ascii=False),
        encoding="utf-8"
    )

    print("\nChunking completed!")
    print(f"Total chunks: {len(chunks)}")
    print(f"Saved to: {OUTPUT_PATH}")

    if chunks:
        print("\nFirst chunk:")
        print(chunks[0]["text"])


if __name__ == "__main__":
    main()
