from io import BytesIO

import pymupdf
from docx import Document

from app.ingestion import parser
from app.ingestion.parser import DocumentParsingError, parse_document


def test_txt_parser_preserves_engineering_values() -> None:
    segments, metadata = parse_document(
        "d1",
        "spec.txt",
        b"Maximum pressure: 10 MPa; operating temperature: -20.5 C.",
    )

    assert len(segments) == 1
    assert "10 MPa" in segments[0].content
    assert "-20.5 C" in segments[0].content
    assert segments[0].source_location == "document body"
    assert metadata == {}


def test_docx_parser_keeps_tables_and_heading_metadata() -> None:
    document = Document()
    document.add_heading("Pressure Limits", level=1)
    document.add_paragraph("Verify the vessel rating.")
    table = document.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Parameter"
    table.cell(0, 1).text = "Value"
    table.cell(1, 0).text = "Pressure"
    table.cell(1, 1).text = "10 MPa"
    output = BytesIO()
    document.save(output)

    segments, _ = parse_document("d2", "spec.docx", output.getvalue())

    assert segments[0].section_heading == "Pressure Limits"
    assert any("Pressure | 10 MPa" in segment.content for segment in segments)


def test_pdf_parser_preserves_page_number_and_table_rows() -> None:
    document = pymupdf.open()
    page = document.new_page()
    page.insert_text((72, 72), "1. Design Data")
    page.insert_text((72, 100), "Allowable pressure: 10 MPa")
    pdf_bytes = document.tobytes()
    document.close()

    segments, _ = parse_document("d3", "spec.pdf", pdf_bytes)

    assert segments
    assert all(segment.page_number == 1 for segment in segments)
    assert any("10 MPa" in segment.content for segment in segments)
    assert any(segment.section_heading == "1. Design Data" for segment in segments)


def test_parser_rejects_unsupported_and_invalid_files() -> None:
    for name, body in (("drawing.png", b"data"), ("broken.pdf", b"not a pdf")):
        try:
            parse_document("d4", name, body)
        except DocumentParsingError:
            continue
        raise AssertionError(f"{name} should not have parsed.")


def test_pdf_parser_uses_ocr_for_pages_without_extractable_text(monkeypatch) -> None:
    document = pymupdf.open()
    document.new_page()
    pdf_bytes = document.tobytes()
    document.close()
    ocr_block = (0, 0, 500, 40, "Rated pressure: 10 MPa", 0, 0)
    ocr_calls = []

    def fake_ocr(page):
        ocr_calls.append(page.number)
        return [ocr_block]

    monkeypatch.setattr(parser, "_ocr_page_blocks", fake_ocr)

    segments, _ = parse_document("scan", "scan.pdf", pdf_bytes)

    assert ocr_calls == [0]
    assert len(segments) == 1
    assert segments[0].page_number == 1
    assert segments[0].document_id == "scan"
    assert "Rated pressure: 10 MPa" in segments[0].content


def test_pdf_parser_reports_ocr_failure_for_scanned_pages(monkeypatch) -> None:
    document = pymupdf.open()
    document.new_page()
    pdf_bytes = document.tobytes()
    document.close()

    def missing_ocr(page):
        raise RuntimeError("Tesseract not found")

    monkeypatch.setattr(parser, "_ocr_page_blocks", missing_ocr)

    try:
        parse_document("scan", "scan.pdf", pdf_bytes)
    except DocumentParsingError as error:
        assert "Tesseract OCR binary" in str(error)
        assert "page 1" in str(error)
    else:
        raise AssertionError("A scanned PDF without OCR must fail explicitly.")


def test_pdf_parser_surfaces_warning_when_ocr_finds_no_text(monkeypatch) -> None:
    document = pymupdf.open()
    document.new_page()
    page = document.new_page()
    page.insert_text((72, 72), "This page contains enough native text for extraction.")
    pdf_bytes = document.tobytes()
    document.close()
    monkeypatch.setattr(parser, "_ocr_page_blocks", lambda page: [])

    segments, metadata = parse_document("scan", "scan.pdf", pdf_bytes)

    assert len(segments) == 1
    assert segments[0].page_number == 2
    assert metadata["ocr_warning"] == "OCR returned no text on page 1."
