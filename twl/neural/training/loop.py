"""The training step and the evaluation metrics."""

from __future__ import annotations

import collections
import statistics

import torch
import torch.nn.functional as F


def train_epoch(
    model,
    loader,
    optimizer,
    device,
    task: str,
    grad_clip: float = 1.0,
) -> float:
    model.train()
    total, n = 0.0, 0
    for data in loader:
        data = data.to(device)
        optimizer.zero_grad()
        out = model(data)
        if task == "regression_rank":
            y = data.y.view(out.shape) if data.y.numel() == out.numel() else data.y
            loss = (
                F.l1_loss(out, y)
                if y.shape == out.shape
                else F.l1_loss(out.squeeze(-1), y)
            )
            metric = loss.item() * data.num_graphs
        elif task == "binary_classification":
            loss = F.binary_cross_entropy_with_logits(out.squeeze(-1), data.y)
            metric = loss.item() * data.num_graphs
        elif task == "betti":
            # Three real outputs (b0, b1, b2), squared error; rounded at evaluation.
            loss = F.mse_loss(out, data.y.view(out.shape))
            metric = loss.item() * data.num_graphs
        else:
            loss = F.cross_entropy(out, data.y.view(-1))
            metric = (out.argmax(-1) == data.y.view(-1)).float().sum().item()
        if not torch.isfinite(loss):
            return float("nan")
        loss.backward()
        if grad_clip and grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        total += metric
        n += data.num_graphs
    return total / n


@torch.no_grad()
def _ranking_accuracy(model, loader, device) -> float:
    """Fraction of enantiomer pairs ordered correctly, after averaging the predictions over the
    conformers of each stereoisomer; a tie scores 0.5."""
    total_pred = collections.defaultdict(float)
    seen = collections.defaultdict(int)
    truth, pair_of = {}, {}
    for data in loader:
        data = data.to(device)
        out = model(data).squeeze(-1)
        for iso, pair, p, y in zip(
            data.iso_id.tolist(),
            data.pair_id.tolist(),
            out.reshape(-1).tolist(),
            data.y.reshape(-1).tolist(),
        ):
            total_pred[iso] += p
            seen[iso] += 1
            truth[iso], pair_of[iso] = y, pair

    by_pair = collections.defaultdict(list)
    for iso, s in total_pred.items():
        by_pair[pair_of[iso]].append((s / seen[iso], truth[iso]))

    right = total = 0.0
    for entries in by_pair.values():
        if len(entries) != 2:
            continue
        (pa, ya), (pb, yb) = entries
        if ya == yb:
            continue
        total += 1
        right += 0.5 if pa == pb else float((pa < pb) == (ya < yb))
    return right / total if total else float("nan")


@torch.no_grad()
def evaluate(model, loader, device, task: str, binary_metric: str = "auc") -> float:
    """The task's validation metric over a loader."""
    model.eval()

    if task == "binary_classification":
        from sklearn.metrics import roc_auc_score

        y_true_all, y_score_all = [], []
        for data in loader:
            data = data.to(device)
            out = model(data).squeeze(-1)
            y_true_all.append(data.y.detach().cpu())
            y_score_all.append(torch.sigmoid(out).detach().cpu())
        y_true = torch.cat(y_true_all).numpy()
        y_score = torch.cat(y_score_all).numpy()
        if binary_metric == "acc":
            return float(((y_score > 0.5) == (y_true > 0.5)).mean())
        return float(roc_auc_score(y_true, y_score))

    if task == "regression_rank":
        return _ranking_accuracy(model, loader, device)

    if task == "betti":
        return statistics.mean(_betti_accuracy(model, loader, device))

    total, n = 0.0, 0
    for data in loader:
        data = data.to(device)
        out = model(data)
        total += (out.argmax(-1) == data.y.view(-1)).float().sum().item()
        n += data.num_graphs
    return total / n


@torch.no_grad()
def _betti_accuracy(model, loader, device) -> list[float]:
    """Accuracy of each rounded Betti number, b0, b1, b2."""
    correct, n = None, 0
    for data in loader:
        data = data.to(device)
        out = model(data)
        y = data.y.view(out.shape)
        hit = (out.clamp(min=0).round() == y).float().sum(0).detach().cpu()
        correct = hit if correct is None else correct + hit
        n += y.size(0)
    return (correct / max(n, 1)).tolist()


@torch.no_grad()
def evaluate_mantra_target(model, loader, device, task: str) -> dict:
    """Test detail for the MANTRA type and Betti targets: the balanced accuracy over the types
    present, or the accuracy of each rounded Betti number."""
    model.eval()
    if task == "betti":
        return dict(zip(("b0_acc", "b1_acc", "b2_acc"), _betti_accuracy(model, loader, device)))
    preds, ys = [], []
    for data in loader:
        data = data.to(device)
        preds.append(model(data).argmax(-1).cpu())
        ys.append(data.y.view(-1).cpu())
    p, y = torch.cat(preds), torch.cat(ys)
    recalls = [float((p[y == c] == c).float().mean()) for c in torch.unique(y).tolist()]
    return {"balanced": sum(recalls) / len(recalls)}


@torch.no_grad()
def evaluate_binary(model, loader, device) -> dict:
    """AUROC, the AUROC of the rounded predictions (balanced accuracy at 0.5) and
    accuracy, per record; the same on the records flagged ``hard`` when present."""
    from sklearn.metrics import roc_auc_score

    model.eval()
    ys, ps, hs = [], [], []
    for data in loader:
        data = data.to(device)
        out = model(data).squeeze(-1)
        ys.append(data.y.detach().cpu().flatten())
        ps.append(torch.sigmoid(out).detach().cpu().flatten())
        if "hard" in data:
            hs.append(data.hard.detach().cpu().flatten())
    y, p = torch.cat(ys).numpy(), torch.cat(ps).numpy()

    def metrics(y, p):
        # AUROC needs both classes; None otherwise.
        r = (p > 0.5).astype(float)
        two = len(y) > 0 and 0 < y.sum() < len(y)
        return {
            "auc": float(roc_auc_score(y, p)) if two else None,
            "balanced": float(roc_auc_score(y, r)) if two else None,
            "acc": float((r == y).mean()) if len(y) else None,
            "n": int(len(y)),
        }

    out = metrics(y, p)
    if hs:
        h = torch.cat(hs).numpy() > 0.5
        out.update({f"hard_{k}": v for k, v in metrics(y[h], p[h]).items()})
    return out
