"""``TWLData``: a PyG ``Data`` that batches rotation-system tensors correctly."""

from __future__ import annotations

import torch
from torch_geometric.data import Data


class TWLData(Data):
    """PyG ``Data`` whose rotation-system tensors batch correctly.

    pi and eta are permutations on darts, so their indices are offset by the
    cumulative edge count when graphs are batched.
    """

    def __cat_dim__(self, key: str, value, *args, **kwargs):
        # tri_index is (3, S): concatenate along S.
        if key in ("tri_index", "tri_index_mirror"):
            return 1
        return super().__cat_dim__(key, value, *args, **kwargs)

    def __inc__(self, key: str, value, *args, **kwargs):
        if key in ("pi", "pi_mirror", "eta"):
            return self.num_edges
        if key in ("tri_index", "tri_index_mirror"):
            # Node indices stay local to the graph (dense, padded batching).
            return 0
        if key in ("tri_graph", "tri_graph_mirror"):
            return 1  # which graph each triple belongs to
        return super().__inc__(key, value, *args, **kwargs)


# Allow-list the class for ``torch.load(weights_only=True)`` of cached .pt files.
torch.serialization.add_safe_globals([TWLData])
try:
    from torch_geometric.data.data import DataEdgeAttr, DataTensorAttr
    from torch_geometric.data.storage import GlobalStorage

    torch.serialization.add_safe_globals([DataEdgeAttr, DataTensorAttr, GlobalStorage])
except ImportError:
    pass
