import numpy as np

from algorithms.ivf_pq import IVFPQIndex
from datasets.preprocessing import as_float32_matrix


class IVFPQRerankIndex(IVFPQIndex):
    """
    IVF-PQ with exact reranking.
    IVF-PQ retrieves approximate candidates.
    Their original vectors are then used to calculate
    exact squared L2 distances.
    The final k neighbors are selected using those
    exact distances.
    """
    def __init__(
        self,
        dimension: int,
        nlist: int = 100,
        M: int = 16,
        nbits: int = 8,
        nprobe: int = 1,
        rerank_candidates: int = 100,
        seed: int = 42,
    ):
        super().__init__(
            dimension=dimension,
            nlist=nlist,
            M=M,
            nbits=nbits,
            nprobe=nprobe,
            seed=seed,
        )
        if rerank_candidates <= 0:
            raise ValueError(
                "rerank_candidates must be positive."
            )
        self.rerank_candidates = rerank_candidates
        self.original_vectors = None

    def add(self, xb: np.ndarray) -> None:
        """
        Add vectors to the compressed IVF-PQ index.
        Also retain the original vectors for exact reranking.
        """
        if not self.is_trained:
            raise RuntimeError(
                "Train the IVF-PQ index before adding vectors."
            )
        xb = as_float32_matrix(
            xb,
            "xb",
            self.dimension,
        )
        # Preserve original, uncompressed vectors.
        self.original_vectors = xb.copy()
        # Add vectors to the compressed index.
        self.index.add(xb)
        self.is_added = True

    def set_rerank_candidates(self, value: int) -> None:
        """Change the number of approximate candidates retrieved."""
        if not isinstance(value, (int, np.integer)):
            raise TypeError(
                "rerank_candidates must be an integer."
            )
        if value <= 0:
            raise ValueError(
                "rerank_candidates must be positive."
            )
        if self.is_added and value > self.index.ntotal:
            raise ValueError(
                "rerank_candidates cannot exceed the database size."
            )
        self.rerank_candidates = int(value)

    def search(
        self,
        xq: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Retrieve approximate candidates and rerank them exactly.
        Returns:
            distances: exact squared L2 distances
            ids: reranked nearest-neighbor IDs
        """
        if not self.is_added:
            raise RuntimeError(
                "Add database vectors before searching."
            )
        if k <= 0 or k > self.index.ntotal:
            raise ValueError(
                "k must be between 1 and the number of indexed vectors."
            )
        if self.rerank_candidates < k:
            raise ValueError(
                "rerank_candidates must be at least k."
            )
        if self.rerank_candidates > self.index.ntotal:
            raise ValueError(
                "rerank_candidates cannot exceed the database size."
            )
        xq = as_float32_matrix(
            xq,
            "xq",
            self.dimension,
        )
        # Retrieve approximate candidates using IVF-PQ.
        _, candidate_ids = self.index.search(
            xq,
            self.rerank_candidates,
        )
        nq = xq.shape[0]
        final_distances = np.full(
            (nq, k),
            np.inf,
            dtype=np.float32,
        )
        final_ids = np.full(
            (nq, k),
            -1,
            dtype=np.int64,
        )
        # Recalculate exact distances for each query.
        for i in range(nq):
            valid_ids = candidate_ids[i]
            valid_ids = valid_ids[
                valid_ids >= 0
            ]
            if valid_ids.size == 0:
                continue
            candidate_vectors = self.original_vectors[
                valid_ids
            ]
            differences = (
                candidate_vectors - xq[i]
            )
            exact_distances = np.sum(
                differences * differences,
                axis=1,
                dtype=np.float32,
            )
            # Sort candidates using exact distances.
            order = np.argsort(
                exact_distances,
                kind="stable",
            )
            selected = order[:k]
            count = selected.size
            final_distances[i, :count] = (
                exact_distances[selected]
            )
            final_ids[i, :count] = (
                valid_ids[selected]
            )
        return final_distances, final_ids

    def rerank_storage_bytes(self) -> int:
        """
        Return the additional storage required for original vectors.
        This is separate from the compressed FAISS index size.
        """
        if self.original_vectors is None:
            return 0
        return int(
            self.original_vectors.nbytes
        )