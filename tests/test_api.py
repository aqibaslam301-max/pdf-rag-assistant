import io

import pytest
from fastapi.testclient import TestClient
from pypdf import PdfWriter

from app.main import DOCUMENTS, app

client = TestClient(app)


@pytest.fixture(autouse=True)
def clear_documents():
    DOCUMENTS.clear()
    yield
    DOCUMENTS.clear()


def upload_text(name="handbook.txt", text="Employees get twenty annual leave days."):
    return client.post(
        "/api/documents",
        files={"file": (name, io.BytesIO(text.encode()), "text/plain")},
    )


def make_pdf_bytes() -> bytes:
    # A minimal one-page PDF with no text layer is hard to build with
    # pypdf alone, so tests use it only for the "no text" error path.
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buffer = io.BytesIO()
    writer.write(buffer)
    return buffer.getvalue()


def test_health():
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_upload_and_ask_flow():
    response = upload_text(
        text=(
            "Employees receive twenty annual leave days every year.\n\n"
            "Remote work is allowed two days per week with manager approval."
        )
    )
    assert response.status_code == 200
    body = response.json()
    assert body["chunks"] >= 1

    answer = client.post(
        "/api/ask", json={"question": "How many annual leave days?"}
    )
    assert answer.status_code == 200
    data = answer.json()
    assert "twenty annual leave days" in data["answer"]
    assert data["sources"][0]["page"] == 1
    assert data["answer_source"] == "extractive"


def test_ask_without_document_is_rejected():
    response = client.post("/api/ask", json={"question": "Anything here?"})
    assert response.status_code == 400


def test_unsupported_file_type_rejected():
    response = client.post(
        "/api/documents",
        files={"file": ("photo.png", io.BytesIO(b"not an image"), "image/png")},
    )
    assert response.status_code == 415


def test_pdf_without_text_rejected():
    response = client.post(
        "/api/documents",
        files={"file": ("scan.pdf", io.BytesIO(make_pdf_bytes()), "application/pdf")},
    )
    assert response.status_code == 422


def test_delete_document():
    document_id = upload_text().json()["id"]
    assert client.delete(f"/api/documents/{document_id}").status_code == 200
    assert client.get("/api/documents").json() == []
    assert client.delete(f"/api/documents/{document_id}").status_code == 404
