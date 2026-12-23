from uuid import uuid4
from chromadb import Documents
from fastapi import UploadFile
from pathlib import Path
import pymupdf


from uuid import uuid4
from pathlib import Path

import pymupdf
from fastapi import UploadFile
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.messages import HumanMessage
from langchain.tools import tool
UPLOAD_DIR = Path("uploads")
updates=[]
custom_events=[]

async def process_document(
    file: UploadFile,
    vector_store
) -> dict:

   
    content = await file.read()

   
    document_id = str(uuid4())

   
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    pdf_path = UPLOAD_DIR / f"{document_id}.pdf"
    pdf_path.write_bytes(content)

    # 4. Extract text page by page
    extracted_documents = []

    with pymupdf.open(pdf_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            page_text = page.get_text("text")

            if page_text.strip():
                extracted_documents.append(
                    Document(
                        page_content=page_text,
                        metadata={
                            "document_id": document_id,
                            "source": file.filename or pdf_path.name,
                            "page": page_number
                        }
                    )
                )

    if not extracted_documents:
        raise ValueError("No readable text found in the uploaded PDF")

    
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(extracted_documents)

    
    vector_store.add_documents(chunks)

    return {
        "document_id": document_id,
        "filename": file.filename,
        "total_chunks": len(chunks),
        "status": "processed"
    }



