"""Tests of `POST /api/attachments/extract` on a live server.

@package tests.test_attachments
"""

from __future__ import annotations

import base64
import json

import pytest

from llm_http_server.core import attachments
from support import FakeEngine, FakeRegistry, make_pdf, http_request, running_server


@pytest.fixture(scope="module")
def extract():
    """Function that uploads a file and returns (status, answer)."""
    with running_server(FakeEngine(), FakeRegistry()) as server:

        def send(name: str, data: bytes | str) -> tuple[int, dict]:
            """Upload bytes, or a text that goes as it is in the base64 field."""
            content = data if isinstance(data, str) else base64.b64encode(data).decode()
            status, _, body = http_request(server, "POST", "/api/attachments/extract",
                                           body={"name": name, "content_base64": content})
            return status, json.loads(body)

        yield send


def test_source_code(extract):
    """Code comes back whole, with its base name and language."""
    code = "def add(a, b):\n    # accents: ação\n    return a + b\n"
    status, body = extract("folder/example.py", code.encode())
    assert status == 200
    assert (body["name"], body["category"], body["language"]) == ("example.py", "code", "python")
    assert body["text"] == code and body["truncated"] is False


@pytest.mark.parametrize("extractor", ["_pypdf_pages", "_pdftotext_pages", "_pure_python_pages"])
def test_pdf_with_several_pages(monkeypatch, extractor):
    """Each extractor marks the pages of a PDF."""
    def sem_pypdf(_dados):
        raise ImportError("pypdf not installed")

    if extractor == "_pypdf_pages":
        pytest.importorskip("pypdf")
    else:
        monkeypatch.setattr(attachments, "_pypdf_pages", sem_pypdf)
    if extractor == "_pdftotext_pages" and not attachments.shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    if extractor == "_pure_python_pages":
        monkeypatch.setattr(attachments, "_pdftotext_pages", lambda _dados: None)
    dados = make_pdf(["First page of the report", "Second page (conclusion)"])
    body = attachments.extract_attachment({"name": "report.pdf", "content_base64": base64.b64encode(dados).decode()})
    assert body["extractor"] == {"_pypdf_pages": "pypdf", "_pdftotext_pages": "pdftotext",
                                 "_pure_python_pages": "internal"}[extractor]
    assert (body["category"], body["pages"]) == ("pdf", 2)
    assert body["text"] == ("--- Page 1 ---\nFirst page of the report\n\n"
                            "--- Page 2 ---\nSecond page (conclusion)")


@pytest.mark.parametrize("name, data, status", [
    ("photo.png", b"\x89PNG\r\n\x1a\n\x00\x00", 415), ("disguised.txt", b"abc\x00def", 415),
    ("fake.pdf", b"this is not a pdf", 422), ("blank.pdf", make_pdf(["   "]), 422),
    ("a.txt", "!!!invalid_base64!!!", 400)],
                         ids=["image", "null-byte", "not-a-pdf", "pdf-without-text", "bad-base64"])
def test_refusals(extract, name, data, status):
    """Binary content, a bad PDF, a PDF without text and invalid base64 are refused with a message."""
    received, body = extract(name, data)
    assert received == status and body["error"]


def test_long_text_is_not_cut(extract):
    """The text comes back whole: the context of the model is the limit."""
    status, body = extract("long.txt", b"a" * 400_500)
    assert (status, body["characters"], body["truncated"], len(body["text"])) == (200, 400_500, False, 400_500)
