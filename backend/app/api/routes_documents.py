from fastapi import APIRouter, Depends, File, HTTPException, UploadFile

from app.api.schemas import DocumentDetail, DocumentOut, ReindexResult, UploadResult
from app.rag.ingestion import IngestionError
from app.services import Services, get_services

router = APIRouter(prefix="/api/documents", tags=["Knowledge Base"])


@router.get("", response_model=list[DocumentOut], summary="List uploaded documents and their ingestion status")
def list_documents(s: Services = Depends(get_services)):
    return s.kb.list_documents()


@router.post("", response_model=UploadResult, summary="Upload and index one or more PDF/TXT files")
async def upload_documents(files: list[UploadFile] = File(...), s: Services = Depends(get_services)):
    cfg = s.cfg()
    max_bytes = s.settings.max_upload_mb * 1024 * 1024
    uploaded, errors = [], []
    for f in files:
        data = await f.read()
        name = (f.filename or "upload.txt").replace("/", "_").replace("\\", "_")
        if len(data) > max_bytes:
            errors.append({"filename": name, "error": f"File exceeds {s.settings.max_upload_mb} MB limit."})
            continue
        try:
            uploaded.append(s.kb.add_document(name, data, cfg["chunk_size"], cfg["chunk_overlap"]))
        except IngestionError as exc:
            errors.append({"filename": name, "error": str(exc)})
    if not uploaded and errors and len(files) == 1:
        raise HTTPException(status_code=422, detail=errors[0]["error"])
    return {"uploaded": uploaded, "errors": errors}


@router.post("/load-samples", response_model=UploadResult, summary="Load the bundled sample documents")
def load_samples(s: Services = Depends(get_services)):
    cfg = s.cfg()
    existing = {d["filename"] for d in s.kb.list_documents()}
    uploaded, errors = [], []
    for p in sorted(s.settings.sample_docs_dir.glob("*.txt")):
        if p.name in existing:
            continue
        try:
            uploaded.append(s.kb.add_document(p.name, p.read_bytes(), cfg["chunk_size"], cfg["chunk_overlap"]))
        except IngestionError as exc:
            errors.append({"filename": p.name, "error": str(exc)})
    return {"uploaded": uploaded, "errors": errors}


@router.post("/reindex", response_model=ReindexResult,
             summary="Re-chunk and re-embed every document with the current chunk settings")
def reindex(s: Services = Depends(get_services)):
    cfg = s.cfg()
    return s.kb.reindex_all(cfg["chunk_size"], cfg["chunk_overlap"])


@router.get("/{doc_id}", response_model=DocumentDetail, summary="Document details including its chunks")
def get_document(doc_id: int, s: Services = Depends(get_services)):
    doc = s.kb.get_document(doc_id)
    if not doc:
        raise HTTPException(404, "Document not found")
    return {**doc, "chunks": s.kb.get_chunks(doc_id)}


@router.delete("/{doc_id}", status_code=204, summary="Delete a document and rebuild the FAISS index")
def delete_document(doc_id: int, s: Services = Depends(get_services)):
    if not s.kb.delete_document(doc_id):
        raise HTTPException(404, "Document not found")
