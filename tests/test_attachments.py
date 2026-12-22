"""Tests of `POST /api/anexos/extrair` on a live server.

@package tests.test_attachments
"""

from __future__ import annotations

import base64
import json

import pytest

from llm_http_server.core import attachments
from support import MotorFalso, RegistroFalso, gerar_pdf, requisitar, servidor_no_ar


@pytest.fixture(scope="module")
def extrair():
    """Function that uploads a file and returns (status, answer)."""
    with servidor_no_ar(MotorFalso(), RegistroFalso()) as servidor:

        def enviar(nome: str, dados: bytes | str) -> tuple[int, dict]:
            """Upload bytes, or a text that goes as it is in the base64 field."""
            conteudo = dados if isinstance(dados, str) else base64.b64encode(dados).decode()
            status, _, corpo = requisitar(servidor, "POST", "/api/anexos/extrair",
                                          corpo={"nome": nome, "conteudo_base64": conteudo})
            return status, json.loads(corpo)

        yield enviar


def test_source_code(extrair):
    """Code comes back whole, with its base name and language."""
    codigo = "def add(a, b):\n    # accents: ação\n    return a + b\n"
    status, corpo = extrair("folder/example.py", codigo.encode())
    assert status == 200
    assert (corpo["name"], corpo["category"], corpo["language"]) == ("example.py", "code", "python")
    assert corpo["text"] == codigo and corpo["truncated"] is False


@pytest.mark.parametrize("extrator", ["_paginas_pypdf", "_paginas_pdftotext", "_paginas_python_puro"])
def test_pdf_with_several_pages(extrair, monkeypatch, extrator):
    """Each extractor marks the pages of a PDF."""
    escolhido = getattr(attachments, extrator)
    if extrator == "_paginas_pypdf":
        pytest.importorskip("pypdf")
    if extrator == "_paginas_pdftotext" and not attachments.shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    monkeypatch.setattr(attachments, "_paginas_pypdf", escolhido)
    status, corpo = extrair("report.pdf", gerar_pdf(["First page of the report", "Second page (conclusion)"]))
    assert (status, corpo["category"], corpo["pages"]) == (200, "pdf", 2)
    assert corpo["text"] == ("--- Page 1 ---\nFirst page of the report\n\n"
                             "--- Page 2 ---\nSecond page (conclusion)")


@pytest.mark.parametrize("nome, dados, status", [
    ("photo.png", b"\x89PNG\r\n\x1a\n\x00\x00", 415), ("disguised.txt", b"abc\x00def", 415),
    ("fake.pdf", b"this is not a pdf", 422), ("blank.pdf", gerar_pdf(["   "]), 422),
    ("a.txt", "!!!invalid_base64!!!", 400)],
    ids=["image", "null-byte", "not-a-pdf", "pdf-without-text", "bad-base64"])
def test_refusals(extrair, nome, dados, status):
    """Binary content, a bad PDF, a PDF without text and invalid base64 are refused with a message."""
    recebido, corpo = extrair(nome, dados)
    assert recebido == status and corpo["error"]


def test_long_text_is_not_cut(extrair):
    """The text comes back whole: the context of the model is the limit."""
    status, corpo = extrair("long.txt", b"a" * 400_500)
    assert (status, corpo["characters"], corpo["truncated"], len(corpo["text"])) == (200, 400_500, False, 400_500)
