def word_overlap_chunks(text: str, chunk_words: int, overlap: int) -> list[str]:
    """Split text into overlapping word chunks."""
    
    words = text.split()
    chunks = []

    for i in range(0,len(words), chunk_words-overlap):

        chunk = words[i:i+chunk_words]

        chunks.append(" ".join(chunk))

        # next original start
        if i + chunk_words >= len(words):
            break

    return chunks
