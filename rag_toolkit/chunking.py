def chunk_text(text: str, size: int = 500, overlap: int = 80) -> list[str]:
    """Sliding-window chunking with overlap; prefers sentence boundaries."""
    if size <= 0 or overlap >= size:
        raise ValueError("require 0 <= overlap < size")
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            boundary = text.rfind(". ", start, end)
            if boundary > start + size // 2:
                end = boundary + 1
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks
