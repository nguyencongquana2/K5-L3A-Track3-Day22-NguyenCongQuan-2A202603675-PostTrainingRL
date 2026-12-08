"""Scalar exercises for grouped policy objectives."""

import math


def _is_finite(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def _is_pos_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool) and val >= 1


def _sample_std(values: list[float]) -> float:
    n = len(values)
    if n <= 1:
        return 0.0
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / (n - 1)
    return math.sqrt(var)


def group_advantages(rewards: list[float], G: int, scale: str = "group",
                     eps: float = 1e-4) -> tuple[list[float], float]:
    """Trả (advantage theo thứ tự, tỷ lệ nhóm zero-std), xem slide 54–57.

    rewards là list số hữu hạn, G là int dương, độ dài là bội của G,
    eps hữu hạn và không âm. Không nhận bool cho tham số số. Ngoài miền
    hoặc scale khác group, batch, none gây ValueError. List rỗng trả
    ([], 0.0). Chia nhóm liên tiếp, luôn trừ trung bình từng nhóm.
    scale=group chia cho std mẫu của nhóm + eps, scale=batch chia cho std
    mẫu của toàn batch + eps, scale=none chỉ trừ trung bình. Std mẫu (sample
    std) chia cho N - 1; nhóm một phần tử có std = 0. Nếu mẫu số bằng 0 thì
    advantage là 0. Đếm nhóm zero-std khi std <= 1e-8 (khớp log của TRL):
    scale=group và none dùng std của nhóm, scale=batch dùng std batch cho
    mọi nhóm. Ngưỡng 1e-8 chỉ dùng để đếm, không thay mẫu số std + eps.
    Ví dụ [1, 0, 0, 1] với G=4 cho ±0.865875430 và tỷ lệ zero-std 0.0.
    """
    if not isinstance(rewards, list) or not all(_is_finite(r) for r in rewards):
        raise ValueError("rewards must be a list of finite numbers")
    if not _is_pos_int(G):
        raise ValueError("G must be a positive int")
    if len(rewards) % G != 0:
        raise ValueError("len(rewards) must be a multiple of G")
    if scale not in ("group", "batch", "none"):
        raise ValueError("scale must be 'group', 'batch', or 'none'")
    if not _is_finite(eps) or eps < 0.0:
        raise ValueError("eps must be a finite non-negative number")

    if not rewards:
        return ([], 0.0)

    vals = [float(r) for r in rewards]
    batch_std = _sample_std(vals) if scale == "batch" else 0.0
    num_groups = len(vals) // G
    advantages: list[float] = []
    zero_std_groups = 0

    for i in range(0, len(vals), G):
        group = vals[i : i + G]
        mean_g = sum(group) / G
        std_g = _sample_std(group)
        ref_std = batch_std if scale == "batch" else std_g
        if ref_std <= 1e-8:
            zero_std_groups += 1
        if scale == "group":
            denom = std_g + float(eps)
        elif scale == "batch":
            denom = batch_std + float(eps)
        else:
            denom = 1.0

        if denom == 0.0:
            advantages.extend([0.0] * G)
        else:
            advantages.extend([(r - mean_g) / denom for r in group])

    return (advantages, zero_std_groups / num_groups)


def clipped_token_loss(ratio: float, adv: float, eps_low: float = 0.2,
                       eps_high: float | None = None) -> float:
    """Trả surrogate loss (một số thực) của một token, xem slide 43–44 và 61.

    ratio là số hữu hạn không âm, adv hữu hạn có thể âm. Hai epsilon
    hữu hạn không âm, eps_high=None dùng eps_low. Ngoài miền hoặc bool
    gây ValueError. Clip ratio vào [1 - eps_low, 1 + eps_high], tính cả
    ratio * adv và clipped_ratio * adv, lấy min rồi đổi dấu. Ví dụ ratio=1.25,
    adv=1 với biên mặc định cho -1.2. Ratio=0.75, adv=-1 cho 0.8.
    """
    if not _is_finite(ratio) or ratio < 0.0:
        raise ValueError("ratio must be a finite non-negative number")
    if not _is_finite(adv):
        raise ValueError("adv must be a finite number")
    if not _is_finite(eps_low) or eps_low < 0.0:
        raise ValueError("eps_low must be a finite non-negative number")
    if eps_high is not None and (not _is_finite(eps_high) or eps_high < 0.0):
        raise ValueError("eps_high must be None or a finite non-negative number")

    hi = float(eps_low) if eps_high is None else float(eps_high)
    lo = float(eps_low)
    r = float(ratio)
    a = float(adv)
    clipped = min(max(r, 1.0 - lo), 1.0 + hi)
    return float(-min(r * a, clipped * a))


def aggregate_loss(per_token: list[list[float]], mask: list[list[int]], loss_type: str) -> float:
    """Trả loss gộp trên một batch, xem slide 56 và 63.

    Hai list lồng nhau phải trùng kích thước theo từng hàng, token loss
    là số hữu hạn và mask là int 0 hoặc 1. Dữ liệu sai hoặc loss_type
    ngoài grpo và dapo gây ValueError. Chỉ lấy token mask=1.
    grpo lấy trung bình token được giữ của từng completion rồi trung
    bình đều các completion, kể cả completion rỗng hoặc toàn mask 0
    có giá trị 0. dapo chia tổng loss được giữ cho tổng số token được
    giữ, hoặc trả 0.0 nếu mẫu số bằng 0. Hai list rỗng trả 0.0.
    Ví dụ [[-1],[1,1,1]] với toàn mask 1 cho GRPO 0.0 và DAPO 0.5.
    """
    if loss_type not in ("grpo", "dapo"):
        raise ValueError("loss_type must be 'grpo' or 'dapo'")
    if not isinstance(per_token, list) or not isinstance(mask, list) or len(per_token) != len(mask):
        raise ValueError("per_token and mask must be lists of equal length")

    for row_l, row_m in zip(per_token, mask):
        if not isinstance(row_l, list) or not isinstance(row_m, list) or len(row_l) != len(row_m):
            raise ValueError("Each row in per_token and mask must be lists of equal length")
        if not all(_is_finite(x) for x in row_l):
            raise ValueError("Token losses must be finite numbers")
        if not all(isinstance(m, int) and not isinstance(m, bool) and m in (0, 1) for m in row_m):
            raise ValueError("Mask values must be int 0 or 1")

    if not per_token:
        return 0.0

    if loss_type == "grpo":
        comp_means: list[float] = []
        for row_l, row_m in zip(per_token, mask):
            kept = [float(l) for l, m in zip(row_l, row_m) if m == 1]
            comp_means.append(sum(kept) / len(kept) if kept else 0.0)
        return sum(comp_means) / len(comp_means)

    total_loss = 0.0
    total_kept = 0
    for row_l, row_m in zip(per_token, mask):
        for l, m in zip(row_l, row_m):
            if m == 1:
                total_loss += float(l)
                total_kept += 1
    if total_kept == 0:
        return 0.0
    return total_loss / total_kept
