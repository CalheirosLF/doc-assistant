"""Simple overlapping word-based text chunking.

Long documents are split into windows of words so each chunk is small
enough to embed well, with a bit of overlap so ideas that cross a chunk
boundary are not lost.
"""


def chunk_text(text: str, chunk_size: int = 120, overlap: int = 20) -> list[str]:
    """Split ``text`` into overlapping chunks of at most ``chunk_size`` words.

    Args:
        text: The document text to split.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of words shared between consecutive chunks.

    Returns:
        A list of chunk strings. Empty or whitespace-only text returns [].
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be >= 0 and smaller than chunk_size")

    words = text.split()
    if not words:
        return []

    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + chunk_size])
        chunks.append(chunk)
        if start + chunk_size >= len(words):
            break
    return chunks
