import pytest

from app.chunking import chunk_text


def test_empty_text_returns_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_short_text_is_a_single_chunk():
    assert chunk_text("um texto curto", chunk_size=120) == ["um texto curto"]


def test_long_text_is_split_with_overlap():
    words = [f"palavra{i}" for i in range(250)]
    chunks = chunk_text(" ".join(words), chunk_size=100, overlap=20)

    assert len(chunks) == 3
    assert all(len(chunk.split()) <= 100 for chunk in chunks)
    # Overlap: the end of chunk 1 reappears at the start of chunk 2.
    assert chunks[0].split()[-20:] == chunks[1].split()[:20]
    # Every word is covered.
    covered = set(" ".join(chunks).split())
    assert covered == set(words)


def test_exact_fit_does_not_create_trailing_chunk():
    text = " ".join(f"w{i}" for i in range(100))
    assert chunk_text(text, chunk_size=100, overlap=20) == [text]


def test_invalid_parameters_raise():
    with pytest.raises(ValueError):
        chunk_text("texto", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("texto", chunk_size=10, overlap=10)
    with pytest.raises(ValueError):
        chunk_text("texto", chunk_size=10, overlap=-1)
