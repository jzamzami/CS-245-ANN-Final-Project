from abc import ABC, abstractmethod
import numpy as np

class ANNIndex(ABC):
    """
    Common interface for all benchmark indexes.
    Search returns (distances, ids), matching the FAISS convention.
    Distances are squared L2 distances.
    """
    def __init__(self, dimension: int):
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self.dimension = dimension
        self.is_trained = False
        self.is_added = False

    def train(self, training_vectors: np.ndarray) -> None:
        """Train the index when required."""
        self.is_trained = True

    @abstractmethod
    def add(self, xb: np.ndarray) -> None:
        """Add database vectors to the index."""

    @abstractmethod
    def search(
        self,
        xq: np.ndarray,
        k: int,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return squared L2 distances and neighbor IDs."""

    @abstractmethod
    def memory_usage(self) -> int:
        """Return serialized index size in bytes."""

    def set_search_parameter(self, value) -> None:
        """Set an algorithm-specific search parameter."""
        raise NotImplementedError(
            f"{self.__class__.__name__} "
            "has no search-time parameter."
        )