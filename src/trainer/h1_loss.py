"""
h1_loss.py -- H1 (gradient-aware) training loss for unstructured point clouds.

The GAOT ellipse data is 2048 scattered nodes per sample (no mesh connectivity),
so the spatial gradient of a field must be *estimated*. For each node we fit a
local linear model over its k nearest neighbours by least squares: the gradient
g (a D-vector per channel) that best explains the neighbour value differences

    minimise_g  sum_j || (p_j - p_i) . g - (u_j - u_i) ||^2

has the closed-form solution  g_i = M_i (u_nbr - u_i),  with
    M_i = (A_i^T A_i)^{-1} A_i^T ,   A_i = [ p_j - p_i ]_{j in nbr(i)}  (k x D).

M_i depends only on the coordinates, so grad is LINEAR in the field values and
therefore differentiable w.r.t. the model prediction. The H1 loss is then

    L_H1 = MSE(pred, y) + grad_weight * MSE(grad pred, grad y)

i.e. the usual value error plus the error in the field's spatial gradient.
"""

import torch
import torch.nn.functional as F


def _knn_grad_operator(coords, k, ridge=1e-6):
    """coords: (B, N, D). Returns (knn_idx (B,N,k) long, M (B,N,D,k))."""
    B, N, D = coords.shape
    k = min(k, N - 1)
    dist = torch.cdist(coords, coords)                              # (B,N,N)
    # k+1 smallest, then drop the self (distance 0) neighbour
    knn = dist.topk(k + 1, dim=-1, largest=False).indices[..., 1:]  # (B,N,k)
    nbr = torch.gather(
        coords.unsqueeze(1).expand(B, N, N, D), 2,
        knn.unsqueeze(-1).expand(B, N, k, D))                       # (B,N,k,D)
    A = nbr - coords.unsqueeze(2)                                   # (B,N,k,D)
    AtA = A.transpose(-1, -2) @ A                                   # (B,N,D,D)
    eye = torch.eye(D, device=coords.device, dtype=coords.dtype)
    AtA = AtA + ridge * eye                                         # ridge for stability
    M = torch.linalg.inv(AtA) @ A.transpose(-1, -2)                # (B,N,D,k)
    return knn, M


def _apply_grad(values, knn, M):
    """values: (B,N,C). knn: (B,N,k). M: (B,N,D,k). Returns grad (B,N,D,C)."""
    B, N, C = values.shape
    k = knn.shape[-1]
    vnbr = torch.gather(
        values.unsqueeze(1).expand(B, N, N, C), 2,
        knn.unsqueeze(-1).expand(B, N, k, C))                       # (B,N,k,C)
    b = vnbr - values.unsqueeze(2)                                  # (B,N,k,C)
    return M @ b                                                    # (B,N,D,C)


def _squeeze_time(t):
    """(B,1,N,C) -> (B,N,C); leave (B,N,C) as is."""
    return t[:, 0] if t.dim() == 4 else t


def h1_loss(pred, y, coords, k=8, grad_weight=1.0):
    """H1 loss = MSE(pred, y) + grad_weight * MSE(grad pred, grad y).

    pred, y   : (B,1,N,C) or (B,N,C)   (normalized field, as the model outputs)
    coords    : (B,1,N,D) or (B,N,D)   (point coordinates; D=2)
    The kNN gradient operator is built once from coords and reused for pred & y.
    """
    pred = _squeeze_time(pred)
    y = _squeeze_time(y)
    coords = _squeeze_time(coords)

    val_mse = F.mse_loss(pred, y)
    knn, M = _knn_grad_operator(coords, k)
    grad_pred = _apply_grad(pred, knn, M)
    grad_y = _apply_grad(y, knn, M)
    grad_mse = F.mse_loss(grad_pred, grad_y)
    return val_mse + grad_weight * grad_mse
