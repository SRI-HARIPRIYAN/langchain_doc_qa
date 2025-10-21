from fastapi import APIRouter,UploadFile,File,HTTPException
import os,tempfile
from app.services.doc_qa_service import DocumentQAService
from app.schema.doc_qa_schema import QueryRequest,QueryResponse
from app.core.logger import logger

router = APIRouter(prefix="/docqa",tags=["Document QA"])
qa_service = DocumentQAService()


@router.post("/upload")
async def upload_document(file:UploadFile = File(...)):
    """Uploads a document, processes, and stores in PostgreSQL."""
    try:
        with tempfile.NamedTemporaryFile(delete=False,suffix=os.path.splitext(file.filename)[1]) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        docs = qa_service.load_document(tmp_path)
        qa_service.store_in_pgvector(docs)
        os.remove(tmp_path)

        return {"message": f"Document '{file.filename}' uploaded and indexed successfully."}
    except Exception as e:
        logger.exception("Error during document upload.")
        raise HTTPException(status_code=500,detail=str(e))

@router.post("/query",response_model=QueryResponse)
async def query_document(request:QueryRequest)->QueryResponse:
    """Ask a question about the uploaded document."""

    try:
        answer = qa_service.answer_query(request.query)
        return QueryResponse(answer = answer)
    except Exception as e:
        logger.exception("Error answering query.")
        raise HTTPException(status_code=500, detail=str(e))