from pypdf import PdfReader
from pathlib import Path 

BASE_DIR= Path(r"base_path") #give main path
PDF_PATH=BASE_DIR/"documents"/ "pdf_name.pdf" #edit pdf name
OUTPUT_DIR=BASE_DIR/"extracted"
OUTPUT_DIR.mkdir(exist_ok=True)

OUTPUT_PATH= OUTPUT_DIR/"extracted_text.txt"

def extract_pdf_text(pdf_path):
    reader=PdfReader(pdf_path)
    extracted_text=[]
    print(f"Extracted pages: {len(reader.pages)}")
    for page_number,page in enumerate(reader.pages,start=1):
        text=page.extract_text()
        if text:
            extracted_text.append(
                f"\n---PAGE:{page_number} ---\n{text}"
            )
        print(f"Extracted page {page_number}")

    return "\n".join(extracted_text)

def main():
    text=extract_pdf_text(PDF_PATH)
    if not text.strip():
        print("No text extracted. This pdf may be scanned")
        return

    OUTPUT_PATH.write_text(text,encoding="utf-8")
    print("\nExtraction completed!")
    print(f"Saved text to: {OUTPUT_PATH}")

    print("\nPreview:")
    print(text[:1000])


if __name__=="__main__":
    main()




