def fixed_char_chunks(text: str, chunk_size: int) -> list[str]:
    """Split text into non-overlapping chunks of size chunk_size."""
    chunks = [text[i:i+chunk_size] for i in range(0,len(text),chunk_size)]
    return chunks
