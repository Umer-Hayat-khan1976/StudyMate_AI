import os
from fastapi.testclient import TestClient
from main import app

client = TestClient(app)

def test_root():
    response = client.get("/")
    assert response.status_code == 200
    assert response.json()["name"] == "StudyMate AI"

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"

def test_documents_list():
    response = client.get("/documents")
    assert response.status_code == 200
    assert "documents" in response.json()

def test_ask_validation_rejects_short_question():
    response = client.post("/ask", json={"question": "hi"})
    assert response.status_code == 422

def test_ask_rejects_empty_question():
    response = client.post("/ask", json={"question": "   "})
    assert response.status_code == 422

def test_document_validation_rejects_short_text():
    response = client.post("/documents", json={"title": "Notes", "text": "too short"})
    assert response.status_code == 422

def test_upload_rejects_unsupported_file():
    response = client.post(
        "/upload",
        files={"file": ("photo.jpg", b"fake-image", "image/jpeg")}
    )
    assert response.status_code == 400

def test_delete_missing_document():
    response = client.delete("/documents/this-file-does-not-exist.txt")
    assert response.status_code == 404
