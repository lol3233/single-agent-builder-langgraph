"""
RAG management endpoints for Vertex AI RAG corpus and file operations.
"""
from fastapi import APIRouter, HTTPException, Depends, File, UploadFile, Form
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import List, Optional
import tempfile
import os
import json
import yaml
import vertexai
from google.auth import default as google_auth_default
from google.oauth2 import service_account
from vertexai.preview import rag

from src.api.models.responses import BaseResponse, StatusEnum

router = APIRouter(prefix="/api/rag", tags=["RAG"])

DEFAULT_PROJECT_ID = "emerging-tech-genai-801758"
DEFAULT_LOCATION = "us-central1"

current_config = {
    "project_id": None,
    "location": None,
    "initialized": False
}

class InitializeRequest(BaseModel):
    project_id: Optional[str] = None
    location: Optional[str] = None

class CorpusCreate(BaseModel):
    name: str
    description: Optional[str] = "Corpus for documents"

class CorpusResponse(BaseModel):
    name: str
    display_name: str
    description: Optional[str] = None

class FileResponse(BaseModel):
    name: str
    display_name: str
    description: Optional[str] = None

class UploadResponse(BaseModel):
    status: str
    message: str
    file_name: Optional[str] = None

class RAGResponse(BaseResponse):
    """RAG operation response."""
    status: StatusEnum = StatusEnum.SUCCESS
    data: Optional[dict] = None


def _get_value(provided: Optional[str], env_key: str, default: Optional[str]) -> Optional[str]:
    return provided or os.getenv(env_key) or default


def _load_credentials():
    """Load Google Cloud credentials from environment or config file."""
    # Prefer GOOGLE_JSON env; fall back to rag_tool.yaml if present; otherwise ADC
    google_json_env = os.getenv("GOOGLE_JSON") or os.getenv("google_json")
    if google_json_env:
        try:
            info = json.loads(google_json_env)
            return service_account.Credentials.from_service_account_info(info)
        except Exception:
            pass

    # Try to load from api/config/rag_tool.yaml
    cfg_path = os.path.join(os.path.dirname(__file__), "..", "config", "rag_tool.yaml")
    cfg_path = os.path.abspath(cfg_path)
    if os.path.exists(cfg_path):
        try:
            with open(cfg_path, "r", encoding="utf-8") as f:
                data = yaml.safe_load(f) or {}
            google_json = data.get("google_json")
            if google_json:
                if isinstance(google_json, str):
                    info = json.loads(google_json)
                else:
                    info = google_json
                return service_account.Credentials.from_service_account_info(info)
        except Exception:
            pass

    # Fallback to Application Default Credentials
    creds, _ = google_auth_default()
    return creds


def _init_vertex_ai(project_id: Optional[str], location: Optional[str]):
    """Initialize Vertex AI with credentials and project settings."""
    creds = _load_credentials()
    # Use provided/env/default project/location; if ADC provides detected project, google-auth default already has it
    project = _get_value(project_id, "GOOGLE_CLOUD_PROJECT", DEFAULT_PROJECT_ID)
    location = _get_value(location, "VERTEX_AI_LOCATION", DEFAULT_LOCATION)
    vertexai.init(project=project, location=location, credentials=creds)
    current_config.update({"project_id": project, "location": location, "initialized": True})


def _check_initialized():
    """Check if Vertex AI is initialized."""
    if not current_config.get("initialized"):
        raise HTTPException(status_code=400, detail="Vertex AI not initialized. Call /api/rag/initialize first.")


def _corpus_resource_by_display(display_name: str) -> Optional[str]:
    """Get corpus resource name by display name."""
    for c in rag.list_corpora():
        if c.display_name == display_name:
            return c.name
    return None


def _corpus_by_display(display_name: str):
    """Get corpus object by display name."""
    for c in rag.list_corpora():
        if c.display_name == display_name:
            return c
    return None


@router.post("/initialize")
async def initialize(req: InitializeRequest):
    """Initialize Vertex AI RAG with project and location settings."""
    try:
        _init_vertex_ai(req.project_id, req.location)
        return RAGResponse(
            message=f"Vertex AI initialized with project: {current_config['project_id']}, location: {current_config['location']}",
            data={
                "success": True,
                "config": current_config.copy()
            }
        )
    except Exception as e:
        current_config["initialized"] = False
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/corpora", response_model=List[CorpusResponse])
async def list_corpora(_: None = Depends(_check_initialized)):
    """List all available RAG corpora."""
    try:
        out: List[CorpusResponse] = []
        for c in rag.list_corpora():
            out.append(CorpusResponse(
                name=c.name,
                display_name=c.display_name,
                description=getattr(c, "description", "")
            ))
        return out
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list corpora: {str(e)}")


@router.post("/corpora", response_model=CorpusResponse)
async def create_corpus(corpus: CorpusCreate, _: None = Depends(_check_initialized)):
    """Create a new RAG corpus."""
    try:
        if _corpus_by_display(corpus.name):
            raise HTTPException(status_code=409, detail=f"Corpus '{corpus.name}' already exists")

        embedding_model_config = rag.EmbeddingModelConfig(
            publisher_model="publishers/google/models/text-embedding-004"
        )
        new_corpus = rag.create_corpus(
            display_name=corpus.name,
            description=corpus.description,
            embedding_model_config=embedding_model_config
        )

        # Persist corpus resource name in api/config/rag_tool.yaml
        config_path = os.path.join(os.path.dirname(__file__), "..", "config", "rag_tool.yaml")
        config_path = os.path.abspath(config_path)
        os.makedirs(os.path.dirname(config_path), exist_ok=True)

        # Merge with existing to preserve google_json if present
        existing = {}
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    existing = yaml.safe_load(f) or {}
            except Exception:
                existing = {}
        existing["corpus_name"] = new_corpus.name

        with open(config_path, "w", encoding="utf-8") as f:
            yaml.safe_dump(existing, f, sort_keys=False)

        return CorpusResponse(
            name=new_corpus.name,
            display_name=new_corpus.display_name,
            description=corpus.description
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create corpus: {str(e)}")


@router.get("/corpora/{corpus_name}", response_model=CorpusResponse)
async def get_corpus(corpus_name: str, _: None = Depends(_check_initialized)):
    """Get details of a specific corpus."""
    try:
        corpus = _corpus_by_display(corpus_name)
        if not corpus:
            raise HTTPException(status_code=404, detail=f"Corpus '{corpus_name}' not found")
        return CorpusResponse(
            name=corpus.name,
            display_name=corpus.display_name,
            description=getattr(corpus, "description", "")
        )
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to get corpus: {str(e)}")


@router.delete("/corpora/{corpus_name}")
async def delete_corpus(corpus_name: str, _: None = Depends(_check_initialized)):
    """Delete a corpus."""
    try:
        corpus = _corpus_by_display(corpus_name)
        if not corpus:
            raise HTTPException(status_code=404, detail=f"Corpus '{corpus_name}' not found")
        rag.delete_corpus(name=corpus.name)
        return RAGResponse(message=f"Corpus '{corpus_name}' deleted successfully")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete corpus: {str(e)}")


@router.get("/corpora/{corpus_name}/files", response_model=List[FileResponse])
async def list_files(corpus_name: str, _: None = Depends(_check_initialized)):
    """List files in a corpus."""
    try:
        corpus_resource_name = _corpus_resource_by_display(corpus_name)
        if not corpus_resource_name:
            raise HTTPException(status_code=404, detail=f"Corpus '{corpus_name}' not found")
        out: List[FileResponse] = []
        for f in rag.list_files(corpus_name=corpus_resource_name):
            out.append(FileResponse(
                name=f.name,
                display_name=f.display_name,
                description=getattr(f, "description", "")
            ))
        return out
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to list files: {str(e)}")


@router.post("/corpora/{corpus_name}/files", response_model=UploadResponse)
async def upload_file(
    corpus_name: str,
    file: UploadFile = File(...),
    display_name: str = Form(...),
    description: str = Form("New upload"),
    _: None = Depends(_check_initialized)
):
    """Upload a file to a corpus."""
    try:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")

        corpus_resource_name = _corpus_resource_by_display(corpus_name)
        if not corpus_resource_name:
            raise HTTPException(status_code=404, detail=f"Corpus '{corpus_name}' not found")

        existing = [f.display_name for f in rag.list_files(corpus_name=corpus_resource_name)]
        if display_name in existing:
            return UploadResponse(
                status="exists",
                message=f"File '{display_name}' already exists. Use PUT to overwrite.",
                file_name=display_name
            )

        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            rag.upload_file(
                corpus_resource_name,
                tmp_path,
                display_name=display_name,
                description=description
            )
            return UploadResponse(
                status="uploaded",
                message=f"File '{display_name}' uploaded successfully",
                file_name=display_name
            )
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    except HTTPException:
        raise
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": f"Failed to upload file: {str(e)}"})


@router.put("/corpora/{corpus_name}/files/{file_name}", response_model=UploadResponse)
async def update_file(
    corpus_name: str,
    file_name: str,
    file: UploadFile = File(...),
    description: str = Form("Updated file"),
    _: None = Depends(_check_initialized)
):
    """Update/replace a file in a corpus."""
    try:
        if not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=400, detail="Only PDF files are allowed")

        corpus_resource_name = _corpus_resource_by_display(corpus_name)
        if not corpus_resource_name:
            raise HTTPException(status_code=404, detail=f"Corpus '{corpus_name}' not found")

        content = await file.read()
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(content)
            tmp_path = tmp.name
        try:
            rag.upload_file(
                corpus_resource_name,
                tmp_path,
                display_name=file_name,
                description=description
            )
            return UploadResponse(
                status="updated",
                message=f"File '{file_name}' updated successfully",
                file_name=file_name
            )
        finally:
            try:
                os.remove(tmp_path)
            except Exception:
                pass
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update file: {str(e)}")


@router.delete("/corpora/{corpus_name}/files/{file_name}")
async def delete_file(corpus_name: str, file_name: str, _: None = Depends(_check_initialized)):
    """Delete a file from a corpus."""
    try:
        corpus_resource_name = _corpus_resource_by_display(corpus_name)
        if not corpus_resource_name:
            raise HTTPException(status_code=404, detail=f"Corpus '{corpus_name}' not found")
        target = None
        for f in rag.list_files(corpus_name=corpus_resource_name):
            if f.display_name == file_name:
                target = f
                break
        if not target:
            raise HTTPException(status_code=404, detail=f"File '{file_name}' not found")
        rag.delete_file(name=target.name)
        return RAGResponse(message=f"File '{file_name}' deleted successfully")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete file: {str(e)}")