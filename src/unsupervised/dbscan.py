from collections.abc import Iterator

import numpy as np


class DBSCAN:
    def __init__(self, eps: float, min_samples: int) -> None:
        """
        Args:
            eps (float): neighbourhood radius.
            min_samples (int): number of points (including the point itself)
                required within eps for a point to be considered a core point.
        """
        self.eps = eps
        self.min_samples = min_samples

        self.labels_ = None   # cluster ids; -1 = noise

    def fit(self, X: np.ndarray) -> "DBSCAN":
        n_samples = X.shape[0]
        # UNVISITED = -2 (sentinel), NOISE = -1, cluster ids start at 0.
        self.labels_ = np.full(n_samples, -2, dtype=int)

        neighbors = self._region_query_all(X)

        cluster_id = 0
        for i in range(n_samples):
            if self.labels_[i] != -2:
                continue   # already visited

            if len(neighbors[i]) < self.min_samples:
                # Not (yet) a core point; provisionally mark as noise.
                # It may later be claimed as a border point by a neighbouring cluster.
                self.labels_[i] = -1
                continue

            # i is a core point: expand a new cluster from it.
            self._expand_cluster(i, neighbors, cluster_id)
            cluster_id += 1

        return self

    def _region_query_all(self, X: np.ndarray) -> list:
        """Precompute, for every point, the indices of points within eps (inclusive)."""
        neighbors = []
        for _, distances in self._distance_blocks(X):
            within_eps = distances <= self.eps
            neighbors.extend(np.flatnonzero(row) for row in within_eps)
        return neighbors

    @staticmethod
    def _distance_blocks(X: np.ndarray, row_block: int = 500) -> Iterator[tuple[int, np.ndarray]]:
        """Yield Euclidean distance rows in blocks using the squared-norm identity."""
        sq_norms = np.sum(X ** 2, axis=1)
        n = X.shape[0]
        for start in range(0, n, row_block):
            end = min(start + row_block, n)
            block = X[start:end]
            sq_dist_block = sq_norms[start:end, None] + sq_norms[None, :] - 2.0 * block @ X.T
            np.maximum(sq_dist_block, 0, out=sq_dist_block)  # clip tiny negative rounding error
            np.sqrt(sq_dist_block, out=sq_dist_block)
            yield start, sq_dist_block.astype(float, copy=False)

    def _expand_cluster(self, seed_idx: int, neighbors: list, cluster_id: int) -> None:
        self.labels_[seed_idx] = cluster_id
        seeds = list(neighbors[seed_idx])

        pos = 0
        while pos < len(seeds):
            q = seeds[pos]
            pos += 1

            if self.labels_[q] == -1:
                # Was marked noise, but is density-reachable: claim as a border point.
                self.labels_[q] = cluster_id
            if self.labels_[q] != -2:
                # Already assigned to this or another cluster during this expansion.
                continue

            self.labels_[q] = cluster_id
            if len(neighbors[q]) >= self.min_samples:
                # q is itself a core point: grow the neighbourhood search.
                for r in neighbors[q]:
                    if self.labels_[r] == -2 or self.labels_[r] == -1:
                        seeds.append(r)

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels_

    @staticmethod
    def k_distance(X: np.ndarray, k: int) -> np.ndarray:
        """
        Helper for the required k-distance plot (spec 2.4.3): for each point,
        compute the distance to its k-th nearest neighbour, sorted ascending.
        Not part of the binding interface, but needed to choose eps near the "knee".
        """
        n = X.shape[0]
        if not -n <= k < n:
            raise IndexError(f"k={k} is out of bounds for {n} points")
        k_dist = np.empty(n, dtype=float)
        # Column 0 includes the point itself; select the same order statistic as sorting.
        for start, distances in DBSCAN._distance_blocks(X):
            distances.partition(k, axis=1)
            k_dist[start:start + len(distances)] = distances[:, k]
        return np.sort(k_dist)

    @property
    def noise_fraction_(self) -> float:
        if self.labels_ is None:
            raise AttributeError("Call fit() before accessing noise_fraction_.")
        return float(np.mean(self.labels_ == -1))
