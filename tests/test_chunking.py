import pytest

from app.chunking import chunk_pages


def test_chunks_keep_page_numbers():
    pages = ["First page about leave policy.", "Second page about salaries."]
    chunks = chunk_pages(pages)
    assert [c.page for c in chunks] == [1, 2]
    assert "leave" in chunks[0].text


def test_long_page_is_split_within_budget():
    page = "\n\n".join(f"Paragraph {i} " + "word " * 40 for i in range(10))
    chunks = chunk_pages([page], max_chars=400, overlap_chars=50)
    assert len(chunks) > 1
    assert all(len(c.text) <= 400 for c in chunks)


def test_overlap_repeats_tail_of_previous_chunk():
    page = "\n\n".join("alpha beta gamma delta " * 12 for _ in range(4))
    chunks = chunk_pages([page], max_chars=300, overlap_chars=60)
    assert len(chunks) > 1
    tail = chunks[0].text[-60:]
    assert tail.split()[-1] in chunks[1].text


def test_empty_pages_produce_no_chunks():
    assert chunk_pages(["", "   "]) == []


def test_invalid_overlap_rejected():
    with pytest.raises(ValueError):
        chunk_pages(["text"], max_chars=100, overlap_chars=100)
