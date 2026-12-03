import faiss

def serialized_index_size(index) -> int:
    """Return the serialized FAISS index size in bytes."""
    return int(
        faiss.serialize_index(index).nbytes
    )

def serialized_index_size_mb(index) -> float:
    """Return serialized FAISS index size in MiB."""
    return serialized_index_size(index) / (1024 ** 2)