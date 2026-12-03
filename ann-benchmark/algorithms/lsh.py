import faiss
import numpy as np
from algorithms.base import ANNIndex
from datasets.preprocessing import as_float32_matrix

class LSHIndex(ANNIndex):
    """
    Random-hyperplane LSH using binary codes and FAISS.
    Database and query vectors are mapped to binary codes using
    random Gaussian hyperplanes.
    FAISS IndexBinaryFlat retrieves the closest codes using
    Hamming distance.
    """
    def __init__(
        self,
        dimension: int,
        n_bits: int = 128,
        seed: int = 42,
    ):
        super().__init__(dimension)
        if n_bits <= 0 or n_bits % 8 != 0:
            raise ValueError(
                "n_bits must be a positive multiple of 8."
            )
        self.n_bits = n_bits
        self.seed = seed
        self.projections = None
        self.index = faiss.IndexBinaryFlat(n_bits)
        self.is_trained = False

    def train(self, training_vectors: np.ndarray) -> None:
        """
        Generate random hyperplanes.
        Each column of the projection matrix represents
        one random hyperplane.
        """
        training_vectors = as_float32_matrix(
            training_vectors,
            "training_vectors",
            self.dimension,
        )
        rng = np.random.default_rng(self.seed)
        self.projections = rng.normal(
            size=(self.dimension, self.n_bits)
        ).astype(np.float32)
        self.is_trained = True

    def encode(self, vectors: np.ndarray) -> np.ndarray:
        """
        Convert vectors into packed binary codes.
        A bit is 1 if the projection is non-negative,
        and 0 otherwise.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Train the LSH index before encoding vectors."
            )
        vectors = as_float32_matrix(
            vectors,
            "vectors",
            self.dimension,
        )
        projected = vectors @ self.projections
        binary_codes = projected >= 0
        packed_codes = np.packbits(
            binary_codes,
            axis=1,
            bitorder="big",
        )
        return np.ascontiguousarray(
            packed_codes,
            dtype=np.uint8,
        )

    def add(self, xb: np.ndarray) -> None:
        """Encode and add database vectors."""
        if not self.is_trained:
            raise RuntimeError(
                "Train the LSH index before adding vectors."
            )
        xb = as_float32_matrix(
            xb,
            "xb",
            self.dimension,
        )
        binary_codes = self.encode(xb)
        self.index.add(binary_codes)
        self.is_added = True

    def search(
        self,
        xq: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Search for the k closest binary codes using Hamming distance.
        Returns:
            distances: Hamming distances
            ids: nearest-neighbor IDs
        """
        if not self.is_added:
            raise RuntimeError(
                "Add database vectors before searching."
            )
        if k <= 0 or k > self.index.ntotal:
            raise ValueError(
                "k must be between 1 and the number of indexed vectors."
            )
        xq = as_float32_matrix(
            xq,
            "xq",
            self.dimension,
        )
        query_codes = self.encode(xq)
        return self.index.search(
            query_codes,
            k,
        )

    def memory_usage(self) -> int:
        """
        Return binary index size plus projection matrix size.
        The projection matrix is required to encode future queries,
        so it is included in the index memory measurement.
        """
        if self.projections is None:
            raise RuntimeError(
                "Train the LSH index before measuring memory."
            )
        index_size = faiss.serialize_index_binary(
            self.index
        ).nbytes
        projection_size = self.projections.nbytes
        return int(
            index_size + projection_size
        )