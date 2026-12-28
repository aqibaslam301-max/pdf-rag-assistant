"""Split document pages into overlapping, page-tagged chunks.

Chunking is the first step of a RAG (retrieval-augmented generation)
pipeline: a whole PDF is too large to search or to hand to a language
model, so it is cut into small passages. Each chunk remembers which
page it came from so answers can cite their source.
"""

from dataclasses import dataclass


@dataclass
class Chunk:
    text: str
    page: int  # 1-based page number the chunk came from
    index: int  # position of the chunk inside its document


def _split_long_paragraph(paragraph: str, max_chars: int) -> list[str]:
    """Hard-split a paragraph that is longer than one chunk."""
    pieces = []
    start = 0
    while start < len(paragraph):
        pieces.append(paragraph[start : start + max_chars])
        start += max_chars
    return pieces


def chunk_pages(
    pages: list[str], max_chars: int = 800, overlap_chars: int = 120
) -> list[Chunk]:
    """Turn page texts into overlapping chunks.

    Paragraphs are packed together until the size budget is full. The
    tail of the previous chunk is repeated at the start of the next one
    (the overlap) so a sentence that straddles a boundary is still
    findable in full in at least one chunk.
    """
    if max_chars <= 0:
        raise ValueError("max_chars must be positive")
    if not 0 <= overlap_chars < max_chars:
        raise ValueError("overlap_chars must be smaller than max_chars")

    chunks: list[Chunk] = []
    for page_number, page_text in enumerate(pages, start=1):
        paragraphs = [p.strip() for p in page_text.split("\n\n") if p.strip()]
        buffer = ""
        for paragraph in paragraphs:
            pieces = (
                _split_long_paragraph(paragraph, max_chars)
                if len(paragraph) > max_chars
                else [paragraph]
            )
            for piece in pieces:
                candidate = f"{buffer}\n\n{piece}" if buffer else piece
                if len(candidate) <= max_chars:
                    buffer = candidate
                    continue
                # Buffer is full: emit it and start the next chunk with
                # an overlap tail so context is not lost at the seam.
                chunks.append(Chunk(buffer, page_number, len(chunks)))
                tail = buffer[-overlap_chars:] if overlap_chars else ""
                buffer = f"{tail}\n\n{piece}" if tail else piece
                if len(buffer) > max_chars:  # piece alone nearly fills it
                    buffer = buffer[-max_chars:]
        if buffer.strip():
            chunks.append(Chunk(buffer, page_number, len(chunks)))
    return chunks
