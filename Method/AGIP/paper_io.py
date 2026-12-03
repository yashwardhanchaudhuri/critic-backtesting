"""Resolve paper inputs and extract text without importing the search pipeline."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from workspace_paths import ARTIFACT_ROOT, artifact_path

import logging

logger = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
MIN_CHARS_PER_PAGE = 80


def resolve_paper_dir(value: str) -> Path:
    direct = Path(value).expanduser()
    for candidate in (direct, artifact_path(direct)):
        if candidate.is_dir():
            return candidate.resolve()
    dataset = ARTIFACT_ROOT / "Datasets/ICLR/data"
    matches = sorted(path for path in dataset.glob("*/*") if path.is_dir() and value.casefold() in path.name.casefold())
    if len(matches) != 1:
        raise FileNotFoundError(f"Expected one paper matching {value!r}; found {len(matches)}. Supply its directory path.")
    return matches[0].resolve()


def pdf_to_paper_json(pdf_path: Path, title: str) -> dict:
    """Preserve the original PyMuPDF text layout and 80-character OCR threshold.

    The previous implementation lived in search.analysis_runner.AnalysisEngine.
    Scanned documents still require the optional Docling OCR dependency.
    """
    pdf_path = Path(pdf_path)
    if not pdf_path.is_file():
        raise FileNotFoundError(pdf_path)
    text = ""
    try:
        import pymupdf
        with pymupdf.open(str(pdf_path)) as document:
            pages = len(document)
            text = "\n\n".join(
                f"--- PAGE {index + 1} ---\n{page.get_text('text').strip()}"
                for index, page in enumerate(document)
            )
        if len(text) / max(pages, 1) < MIN_CHARS_PER_PAGE:
            text = ""
    except Exception as error:
        logger.warning("PyMuPDF extraction failed; trying optional OCR: %s", error)
    if not text:
        try:
            from docling.document_converter import DocumentConverter, PdfFormatOption
            from docling.datamodel.pipeline_options import PdfPipelineOptions, AcceleratorOptions, AcceleratorDevice
        except ImportError as error:
            raise RuntimeError("This PDF needs OCR. Install Docling in a separate OCR environment.") from error
        try:
            import torch
            device = AcceleratorDevice.CUDA if torch.cuda.is_available() else AcceleratorDevice.AUTO
        except ImportError:
            device = AcceleratorDevice.AUTO
        options = PdfPipelineOptions()
        options.accelerator_options = AcceleratorOptions(device=device, num_threads=8)
        converter = DocumentConverter(format_options={"pdf": PdfFormatOption(pipeline_options=options)})
        text = converter.convert(str(pdf_path)).document.export_to_markdown()
    if not text.strip():
        raise RuntimeError(f"No text extracted from {pdf_path}")
    return {"_meta": {"title": title, "source": str(pdf_path)}, "full_text": text}
