from app.chunking import chunk_pages
from app.retrieval import TfidfIndex, extractive_answer, tokenize

PAGES = [
    "Employees receive twenty annual leave days every year. "
    "Unused leave can be carried over for three months.",
    "The office kitchen provides free tea and coffee. "
    "Lunch is served between one and two in the afternoon.",
    "Remote work is allowed two days per week. "
    "Employees must inform their manager before working from home.",
]


def build_index():
    return TfidfIndex(chunk_pages(PAGES))


def test_tokenize_drops_stopwords():
    assert tokenize("What is the leave policy?") == ["leave", "policy"]


def test_search_ranks_relevant_chunk_first():
    results = build_index().search("How many annual leave days?")
    assert results
    assert results[0].chunk.page == 1
    assert results[0].score > 0


def test_search_finds_remote_work_chunk():
    results = build_index().search("working from home rules")
    assert results[0].chunk.page == 3


def test_search_with_no_overlap_returns_empty():
    assert build_index().search("quantum physics equations") == []


def test_extractive_answer_uses_document_sentences():
    index = build_index()
    results = index.search("annual leave days")
    answer = extractive_answer("annual leave days", results)
    assert "twenty annual leave days" in answer


def test_extractive_answer_admits_when_not_found():
    answer = extractive_answer("stock options", [])
    assert "could not find" in answer
