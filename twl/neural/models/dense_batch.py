"""Dense padded batching for the pair-state models: each graph is padded to the batch maximum
with a mask."""

from __future__ import annotations

import torch


def densify(data, continuous_edges: bool = False) -> dict:
    """Dense tensors from a PyG Data/Batch, with the precomputed triples."""
    from torch_geometric.utils import to_dense_adj, to_dense_batch

    batch = getattr(data, "batch", None)
    if batch is None:
        batch = torch.zeros(data.num_nodes, dtype=torch.long, device=data.x.device)

    x, mask = to_dense_batch(data.x, batch)
    adj = to_dense_adj(data.edge_index, batch, max_num_nodes=x.size(1))

    edge_attr = None
    if continuous_edges and getattr(data, "edge_attr", None) is not None:
        edge_attr = to_dense_adj(
            data.edge_index,
            batch,
            edge_attr=data.edge_attr.float(),
            max_num_nodes=x.size(1),
        )

    out = {"x": x, "adj": adj, "mask": mask, "edge_attr": edge_attr}
    out.update(_triples(data))
    return out


#: The atomic type of a pair of darts (d, e), one channel each.
PAIR_BITS = ("d=e", "Rs(d,e)", "Rs(e,d)", "Rt(d,e)", "Rs(d,d)", "Rs(e,e)")


def _darts(data) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each dart's graph and its index in the graph, and each graph's first dart and number of darts. The darts of a
    graph are its ``edge_index`` columns, in order."""
    src = data.edge_index[0]
    batch = getattr(data, "batch", None)
    graph = batch[src] if batch is not None else torch.zeros_like(src)
    count = torch.bincount(graph, minlength=int(data.num_graphs) if batch is not None else 1)
    start = torch.cumsum(count, 0) - count
    return graph, torch.arange(src.numel(), device=src.device) - start[graph], start, count


def dart_atoms(data, pi: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """The atomic types of all pairs of darts, padded per graph, ``(B, N, N, 6)``, and the dart mask ``(B, N)``.
    sigma is ``pi`` (default ``data.pi``; the mirror pass gives ``data.pi_mirror``) and tau is ``eta``."""
    graph, dart, start, count = _darts(data)
    B, N, dev = count.numel(), int(count.max()), graph.device
    mask = torch.zeros(B, N, dtype=torch.bool, device=dev)
    mask[graph, dart] = True
    pi = (data.pi if pi is None else pi) - start[graph]
    eta = data.eta - start[graph]
    As = torch.zeros(B, N, N, dtype=torch.bool, device=dev)
    At = torch.zeros_like(As)
    As[graph, dart, pi] = True
    At[graph, dart, eta] = True
    leaf = torch.zeros(B, N, dtype=torch.bool, device=dev)
    leaf[graph, dart] = pi == dart
    pm = mask[:, :, None] & mask[:, None, :]
    eye = torch.eye(N, dtype=torch.bool, device=dev).expand(B, N, N)
    atoms = torch.stack([eye & pm, As, As.transpose(1, 2), At, leaf[:, :, None] & pm, leaf[:, None, :] & pm], -1)
    return atoms.float(), mask


def dart_features(data, vertex: bool, edge: bool) -> torch.Tensor:
    """Each dart's input features, padded per graph, ``(B, N, F)``: the features ``x`` of its tail vertex and/or its
    own edge features ``edge_attr``, concatenated in that order."""
    graph, dart, _, count = _darts(data)
    parts = ([data.x[data.edge_index[0]].float()] if vertex else []) + ([data.edge_attr.float()] if edge else [])
    feats = torch.cat(parts, -1)
    out = torch.zeros(count.numel(), int(count.max()), feats.size(-1), device=feats.device)
    out[graph, dart] = feats
    return out


def _triples(data) -> dict:
    """The precomputed triples of pi and, when present, of the mirror rotation."""
    out = {"tri": None, "bits": None, "tri_mirror": None, "bits_mirror": None}
    if getattr(data, "tri_index", None) is not None:
        out["tri"] = (data.tri_graph, data.tri_index[0], data.tri_index[1], data.tri_index[2])
        out["bits"] = data.tri_bits
    if getattr(data, "tri_index_mirror", None) is not None:
        out["tri_mirror"] = (data.tri_graph_mirror, data.tri_index_mirror[0], data.tri_index_mirror[1], data.tri_index_mirror[2])
        out["bits_mirror"] = data.tri_bits_mirror
    return out
