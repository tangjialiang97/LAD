import torch


def cal_similarity(x, y, *, eps=1e-8):
    """Eq. (13): one nonnegative cosine score per variable, shaped [B, 1, V]."""
    if x.shape != y.shape or x.ndim != 3:
        raise ValueError("Expected matching forecasts of shape [B, T, V].")

    # Accumulate in at least float32 so that eps survives mixed precision.
    dtype = torch.promote_types(x.dtype, y.dtype)
    if dtype in (torch.float16, torch.bfloat16):
        x, y = x.float(), y.float()
    dot = (x * y).sum(dim=1, keepdim=True)
    norm_x = torch.linalg.vector_norm(x, dim=1, keepdim=True)
    norm_y = torch.linalg.vector_norm(y, dim=1, keepdim=True)
    return (dot / (norm_x * norm_y + eps)).clamp_min(0).to(dtype)
