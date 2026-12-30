"""PDF media classification and request budget regressions, without a server or an engine."""

import base64
import io
from types import SimpleNamespace

import pytest

from llm_http_server.contract import Capabilities, InvalidRequest, MediaBudget
from llm_http_server.core import attachments
from llm_http_server.core.attachments import AttachmentError, PROTECTED_PDF_MESSAGE, UNREAD_IMAGE_NOTE, UNREAD_PAGE_NOTE
from llm_http_server.core.attachments import extract_attachment, read_pdf
from llm_http_server.translators.media import MediaReader, MediaRefusal


FOLHA = "q 612 0 0 792 0 0 cm /Im0 Do Q"
CARIMBO = "Digitally signed on December 12, 2026. Verification code: 4821-7734-3928."
CORPO = "This document contains a complete and useful text layer. " * 10


def montar_pdf(paginas):
    """Build a PDF with text and optional image placement operators on each page."""
    filhos = " ".join(f"{5 + 2 * i} 0 R" for i in range(len(paginas)))
    objetos = [b"<< /Type /Catalog /Pages 2 0 R >>",
               f"<< /Type /Pages /Kids [{filhos}] /Count {len(paginas)} >>".encode(),
               b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
               b"<< /Type /XObject /Subtype /Image /Width 1 /Height 1 /ColorSpace /DeviceGray "
               b"/BitsPerComponent 8 /Length 1 >>\nstream\n\x80\nendstream"]
    for indice, (texto, desenho) in enumerate(paginas):
        fluxo = f"{desenho}\nBT /F1 12 Tf 72 720 Td ({texto}) Tj ET\n".encode("latin-1")
        objetos.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
                       b"/Resources << /Font << /F1 3 0 R >> /XObject << /Im0 4 0 R >> >> /Contents %d 0 R >>"
                       % (6 + 2 * indice))
        objetos.append(b"<< /Length %d >>\nstream\n%s\nendstream" % (len(fluxo), fluxo))
    saida = bytearray(b"%PDF-1.5\n")
    posicoes = []
    for numero, objeto in enumerate(objetos, start=1):
        posicoes.append(len(saida))
        saida += b"%d 0 obj\n%s\nendobj\n" % (numero, objeto)
    referencia = len(saida)
    saida += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objetos) + 1)
    saida += b"".join(b"%010d 00000 n \n" % posicao for posicao in posicoes)
    saida += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objetos) + 1, referencia)
    return bytes(saida)


def ler_api(dados, visao=False):
    motor = SimpleNamespace(capabilities=Capabilities(1, 4096, media=frozenset({"pdf"} if visao else ())),
                            prepare_media=lambda midia, _orcamento: midia)
    return MediaReader(motor).pdf("application/pdf", dados, "file.pdf", "PDF")


def ler_anexo(dados):
    return extract_attachment({"name": "file.pdf", "content_base64": base64.b64encode(dados).decode()})


@pytest.mark.parametrize('operador', ['sc', 'scn', 'SC', 'SCN', 'rg', 'k'])
def test_branco_so_em_espaco_conhecido(operador):
    pytest.importorskip('pypdf')
    cor = '0 0 0 0' if operador == 'k' else '1 1 1'
    desenho = f'{cor} {operador} 72 72 300 300 re ' + ('S' if operador.isupper() else 'f')
    conteudo = read_pdf(montar_pdf([(CORPO, ''), ('', desenho)]))
    assert conteudo.scanned_pages == (() if operador in ('rg', 'k') else (2,))


@pytest.mark.parametrize("texto", ["Scanned with CamScanner", CARIMBO])
def test_pdf_com_carimbo(texto):
    pytest.importorskip("pypdf")
    dados = montar_pdf([(texto, FOLHA)] * 3)
    anexo = ler_anexo(dados)
    assert anexo["scanned_pages"] == 3
    assert anexo["text"].count(texto) == anexo["text"].count(UNREAD_IMAGE_NOTE) == 3
    assert ler_api(dados, visao=True)["media"].data == dados
    with pytest.raises(InvalidRequest) as erro:
        ler_api(dados)
    assert erro.value.refusal == "vision_missing"


def test_pdf_misto_preserva_imagens_e_pula_paginas_em_branco():
    pytest.importorskip("pypdf")
    dados = montar_pdf([(CORPO, ""), ("", ""), (CARIMBO, FOLHA)])
    assert ler_anexo(dados)["scanned_pages"] == 1
    assert CARIMBO in ler_api(dados) and UNREAD_IMAGE_NOTE in ler_api(dados)
    midia = ler_api(dados, visao=True)["media"]
    assert midia.data == dados and midia.scanned_pages == (3,)
    assert CORPO.strip() in midia.page_texts[0] and midia.page_texts[1] == ""
    assert midia.page_texts[2] == "\n\n--- Page 3 ---\n"


@pytest.mark.parametrize("texto,desenho", [("Access code: 4821-77", ""), (CARIMBO, "q 60 0 0 60 0 0 cm /Im0 Do Q"),
                                            (CORPO, FOLHA), (CORPO, "")])
def test_pdf_de_texto_com_verso_vazio(texto, desenho):
    pytest.importorskip("pypdf")
    dados = montar_pdf([(texto, desenho), ("", "")])
    assert ler_api(dados) == ler_api(dados, visao=True) == f"[PDF: file.pdf]\n--- Page 1 ---\n{texto.strip()}"
    assert ler_anexo(dados)["scanned_pages"] == 0


@pytest.mark.parametrize("texto_branco", ["", "   "])
def test_pdf_so_com_paginas_vazias(texto_branco):
    pytest.importorskip("pypdf")
    dados = montar_pdf([(texto_branco, ""), ("", "BT /F1 12 Tf [() 120 ( )] TJ ET")])
    assert not read_pdf(dados).is_scanned
    with pytest.raises(MediaRefusal, match="no readable text or visible page content"):
        ler_api(dados, visao=True)


@pytest.mark.parametrize("desenho", [FOLHA, "q 2 0 0 2 0 0 cm 0 396 -306 0 306 0 cm /Im0 Do Q"])
def test_pdf_digitalizado_com_verso_vazio(desenho):
    pytest.importorskip("pypdf")
    dados = montar_pdf([(CARIMBO, desenho), ("", "")])
    midia = ler_api(dados, visao=True)["media"]
    assert midia.data == dados and midia.scanned_pages == (1,)
    assert midia.page_texts[1] == ""


@pytest.mark.parametrize("algoritmo", ["AES-128", "AES-256"])
@pytest.mark.parametrize("senha", ["", "fixture-secret"])
def test_pdf_aes(algoritmo, senha, monkeypatch):
    pypdf = pytest.importorskip("pypdf")
    pytest.importorskip("cryptography")
    claro = montar_pdf([(CORPO, "")])
    escritor = pypdf.PdfWriter()
    escritor.append(pypdf.PdfReader(io.BytesIO(claro)))
    escritor.encrypt(senha, "fixture-owner", algorithm=algoritmo)
    saida = io.BytesIO()
    escritor.write(saida)
    dados = saida.getvalue()
    if senha:
        with pytest.raises(AttachmentError, match=PROTECTED_PDF_MESSAGE):
            ler_anexo(dados)
        with pytest.raises(MediaRefusal, match=PROTECTED_PDF_MESSAGE):
            ler_api(dados)
    else:
        assert ler_anexo(dados)["text"] == CORPO.strip()
        assert ler_api(dados) == f"[PDF: file.pdf]\n{CORPO.strip()}"

    def indisponivel(_dados):
        raise ImportError("pypdf not installed")

    monkeypatch.setattr(attachments, "_pypdf_pages", indisponivel)
    monkeypatch.setattr(attachments, "_pdftotext_pages", lambda _dados: pytest.fail("encrypted PDF reached pdftotext"))
    with pytest.raises(AttachmentError, match="encrypted PDF support requires"):
        ler_anexo(dados)


@pytest.fixture
def sem_pypdf(monkeypatch):
    def indisponivel(_dados):
        raise ImportError("pypdf not installed")

    monkeypatch.setattr(attachments, "_pypdf_pages", indisponivel)


def test_pdftotext_preserva_digitalizacao_depois_de_capa_curta(sem_pypdf):
    if not attachments.shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    dados = montar_pdf([("Contract", ""), ("", FOLHA)])
    anexo = ler_anexo(dados)
    assert anexo["extractor"] == "pdftotext" and anexo["scanned_pages"] == 1
    assert "Contract" in anexo["text"] and UNREAD_PAGE_NOTE in anexo["text"]
    midia = ler_api(dados, visao=True)["media"]
    assert midia.data == dados and midia.scanned_pages == (2,)
    assert "Contract" in midia.page_texts[0]
    assert UNREAD_PAGE_NOTE in ler_api(dados)


@pytest.mark.parametrize("marcador", [0, 2, 32])
def test_anotacao_oculta_nao_torna_pdf_digitalizado(marcador):
    pypdf = pytest.importorskip("pypdf")
    texto = "Access code: 4821-77"
    escritor = pypdf.PdfWriter()
    escritor.append(pypdf.PdfReader(io.BytesIO(montar_pdf([(texto, "")]))))
    from pypdf.generic import DictionaryObject, NameObject, NumberObject, RectangleObject

    escritor.add_annotation(0, DictionaryObject({
        NameObject("/Subtype"): NameObject("/Stamp"), NameObject("/F"): NumberObject(marcador),
        NameObject("/Rect"): RectangleObject((0, 0, 100, 100)), NameObject("/AP"): DictionaryObject(),
    }))
    saida = io.BytesIO()
    escritor.write(saida)
    if marcador:
        assert ler_api(saida.getvalue()) == f"[PDF: file.pdf]\n{texto}"
    else:
        with pytest.raises(InvalidRequest) as erro:
            ler_api(saida.getvalue())
        assert erro.value.refusal == "vision_missing"


def test_imagem_inline_acima_do_limite_de_inspecao():
    pytest.importorskip("pypdf")
    desenho = "q 612 0 0 792 0 0 cm BI /W 512 /H 520 /CS /G /BPC 8 ID " + "\x80" * (512 * 520) + "\nEI Q"
    assert len(desenho) > attachments.MAX_CONTENT_BYTES
    dados = montar_pdf([(CARIMBO, desenho)])
    anexo = ler_anexo(dados)
    assert anexo["scanned_pages"] == 1 and UNREAD_IMAGE_NOTE in anexo["text"]
    assert CARIMBO in ler_api(dados) and UNREAD_IMAGE_NOTE in ler_api(dados)
    midia = ler_api(dados, visao=True)["media"]
    assert midia.data == dados and midia.scanned_pages == (1,)
    assert CARIMBO in midia.page_texts[0]


@pytest.mark.parametrize("extrator", ["pdftotext", "internal"])
def test_encrypt_no_texto_nao_e_entrada_do_trailer(sem_pypdf, monkeypatch, extrator):
    if extrator == "internal":
        monkeypatch.setattr(attachments, "_pdftotext_pages", lambda _dados: None)
    elif not attachments.shutil.which("pdftotext"):
        pytest.skip("pdftotext is not installed")
    texto = "The example /Encrypt 12 0 R is printed on this page."
    anexo = ler_anexo(montar_pdf([(texto, "")]))
    assert (anexo["extractor"], anexo["text"]) == (extrator, texto)


@pytest.mark.parametrize("chave,protegido", [(b"", False), (b"/Encr#79pt 2 0 R", True)])
def test_criptografia_no_dicionario_do_fluxo_de_referencias(chave, protegido):
    inicio = b"%PDF-1.5\n1 0 obj\n<< /Length 25 >>\nstream\n/Encrypt 12 0 R\nendstream\nendobj\n"
    dados = (inicio + b"3 0 obj\n<< /Type /XRef /Size 4 /W [1 4 2] /Length 0 " + chave
             + b" >>\nstream\nendstream\nendobj\nstartxref\n%d\n%%%%EOF\n" % len(inicio))
    assert attachments._trailer_criptografado(dados) is protegido


@pytest.mark.parametrize("somente_contagem", [False, True])
def test_limite_midia_informa_que_historico_conta(somente_contagem):
    orcamento = MediaBudget(Capabilities(1, 4096, max_media_tokens=2048), count_only=somente_contagem)
    orcamento.reserve(2048)
    with pytest.raises(InvalidRequest, match="conversation history counts") as erro:
        orcamento.reserve(1)
    assert "2049 tokens" in str(erro.value)
