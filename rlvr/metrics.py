"""Pass-at-k and paired, family-stratified intervals."""

from collections import defaultdict
import math
import random


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def _is_finite(val: object) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(val)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Trả ước lượng pass@k, xem slide 89–90.

    n, c, k là int, không nhận bool. Đòi 1 ≤ k ≤ n và 0 ≤ c ≤ n,
    ngoài miền gây ValueError. Lấy một trừ xác suất rút k mẫu sai
    không hoàn lại trong n mẫu có c đúng, xác suất đó bằng 0 khi n-c < k.
    Trả float. Ví dụ n=4, c=2, k=2 cho 5/6.
    """
    if not (_is_int(n) and _is_int(c) and _is_int(k)):
        raise ValueError("n, c, k must be ints")
    if not (1 <= k <= n) or not (0 <= c <= n):
        raise ValueError("Require 1 <= k <= n and 0 <= c <= n")
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def paired_bootstrap(a: dict[str, float], b: dict[str, float], families: dict[str, str],
                     iters: int = 2000, seed: int = 2209) -> tuple[float, float, float]:
    """Trả (mean(a-b), lo 95%, hi 95%), xem slide 90 và 93.

    Ba dict phải có cùng tập ID str khác rỗng và ít nhất một ID. a và b
    chứa số hữu hạn, families chứa tên họ str khác rỗng. iters là int
    dương, seed là int, không nhận bool cho tham số số. Đầu vào sai gây
    ValueError. Sắp họ rồi ID theo thứ tự từ điển. Trong mỗi vòng, từ
    cùng một random.Random(seed), mỗi họ m ID lấy m lần với hoàn lại
    bằng randrange(m), dùng cùng ID cho a và b. Tính trung bình delta
    trên toàn bộ ID đã lấy, nên họ góp theo số ID của nó. Điểm ước lượng
    dùng toàn bộ cặp gốc, không lấy trung bình các vòng.
    Sắp các trung bình vòng, dùng chỉ số zero-based ceil(p*iters)-1 với
    p=0.025 và 0.975, không nội suy hay làm tròn giá trị trả về. Với
    2000 vòng, chỉ số là 49 và 1949. Nếu mọi delta là 0.25, cả ba số
    trả về đều bằng 0.25, kể cả họ một phần tử.
    """
    if not (isinstance(a, dict) and isinstance(b, dict) and isinstance(families, dict)):
        raise ValueError("a, b, families must be dicts")
    if not a or set(a.keys()) != set(b.keys()) or set(a.keys()) != set(families.keys()):
        raise ValueError("a, b, families must be non-empty with identical keys")
    if not _is_int(iters) or iters < 1:
        raise ValueError("iters must be a positive int")
    if not _is_int(seed):
        raise ValueError("seed must be an int")

    by_family: dict[str, list[float]] = defaultdict(list)
    all_deltas: list[float] = []

    for id_ in sorted(a.keys()):
        if not isinstance(id_, str) or not id_:
            raise ValueError("IDs must be non-empty strings")
        va, vb, fam = a[id_], b[id_], families[id_]
        if not _is_finite(va) or not _is_finite(vb):
            raise ValueError("Scores in a and b must be finite numbers")
        if not isinstance(fam, str) or not fam:
            raise ValueError("Family names must be non-empty strings")
        delta = float(va) - float(vb)
        all_deltas.append(delta)
        by_family[fam].append(delta)

    point_est = sum(all_deltas) / len(all_deltas)
    grouped_deltas = [by_family[fam] for fam in sorted(by_family.keys())]
    total_ids = len(all_deltas)

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(iters):
        total = 0.0
        for fam_deltas in grouped_deltas:
            m = len(fam_deltas)
            for _ in range(m):
                total += fam_deltas[rng.randrange(m)]
        boot_means.append(total / total_ids)

    boot_means.sort()
    lo_idx = max(0, math.ceil(0.025 * iters) - 1)
    hi_idx = max(0, math.ceil(0.975 * iters) - 1)
    return (float(point_est), float(boot_means[lo_idx]), float(boot_means[hi_idx]))


def summarize(rows: list[dict], k_list=(1, 4)) -> dict:
    """Gộp completion đã chấm theo checkpoint và họ, xem slide 87–91.

    Mỗi dòng có checkpoint, family, id là str khác rỗng, sample_idx
    int không âm, greedy/formatted/truncated là bool, correct là int 0
    hoặc 1, length là int không âm. Mỗi cặp checkpoint và id có một họ,
    ít nhất một mẫu thường và đúng một greedy. Không trùng sample_idx
    trong cặp. k_list là dãy int dương duy nhất, k ≤ số mẫu thường của
    mọi cặp. Schema hoặc miền sai gây ValueError. Rows rỗng trả {}.
    Trả dict checkpoint theo thứ tự tên. Mỗi checkpoint có pass_at_<k>
    (trung bình đều pass@k của từng id trên mẫu thường), greedy_accuracy
    (trung bình correct trên greedy), format_rate, truncation_rate và
    mean_length (trung bình đều trên mọi dòng gồm greedy), và by_family.
    by_family sắp theo tên họ và dùng các khóa số tương tự trên mỗi họ.
    Không làm tròn. Ví dụ bốn mẫu thường, hai correct, một greedy đúng
    có pass_at_1=0.5, pass_at_4=1.0 và greedy_accuracy=1.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")
    if not isinstance(k_list, (list, tuple)) or not k_list:
        raise ValueError("k_list must be a non-empty sequence")
    if not all(_is_int(k) and k >= 1 for k in k_list) or len(set(k_list)) != len(k_list):
        raise ValueError("k_list must contain unique positive ints")

    if not rows:
        return {}

    by_ckpt: dict[str, list[dict]] = defaultdict(list)
    pair_rows: dict[tuple[str, str], list[dict]] = defaultdict(list)
    pair_families: dict[tuple[str, str], str] = {}
    pair_sample_idxs: dict[tuple[str, str], set[int]] = defaultdict(set)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        fam = row.get("family")
        row_id = row.get("id")
        sample_idx = row.get("sample_idx")
        greedy = row.get("greedy")
        formatted = row.get("formatted")
        truncated = row.get("truncated")
        correct = row.get("correct")
        length = row.get("length")

        if not (isinstance(ckpt, str) and ckpt and isinstance(fam, str) and fam and isinstance(row_id, str) and row_id):
            raise ValueError("checkpoint, family, id must be non-empty strings")
        if not (_is_int(sample_idx) and sample_idx >= 0):
            raise ValueError("sample_idx must be a non-negative int")
        if not (isinstance(greedy, bool) and isinstance(formatted, bool) and isinstance(truncated, bool)):
            raise ValueError("greedy, formatted, truncated must be bool")
        if not (_is_int(correct) and correct in (0, 1)):
            raise ValueError("correct must be int 0 or 1")
        if not (_is_int(length) and length >= 0):
            raise ValueError("length must be a non-negative int")

        pair = (ckpt, row_id)
        if pair in pair_families and pair_families[pair] != fam:
            raise ValueError("Inconsistent family for (checkpoint, id)")
        pair_families[pair] = fam
        if sample_idx in pair_sample_idxs[pair]:
            raise ValueError("Duplicate sample_idx for (checkpoint, id)")
        pair_sample_idxs[pair].add(sample_idx)

        pair_rows[pair].append(row)
        by_ckpt[ckpt].append(row)

    max_k = max(k_list)
    for pair, p_rows in pair_rows.items():
        greedy_count = sum(1 for r in p_rows if r["greedy"])
        non_greedy_count = len(p_rows) - greedy_count
        if greedy_count != 1:
            raise ValueError(f"Expected exactly 1 greedy row for {pair}")
        if non_greedy_count < 1 or max_k > non_greedy_count:
            raise ValueError(f"Not enough non-greedy samples for {pair}")

    def aggregate(group_rows: list[dict]) -> dict:
        by_id: dict[str, list[dict]] = defaultdict(list)
        for r in group_rows:
            by_id[r["id"]].append(r)

        id_list = sorted(by_id.keys())
        result: dict[str, float] = {}
        for k in k_list:
            vals = []
            for id_ in id_list:
                sampled = [r for r in by_id[id_] if not r["greedy"]]
                vals.append(pass_at_k(len(sampled), sum(r["correct"] for r in sampled), k))
            result[f"pass_at_{k}"] = sum(vals) / len(vals)

        greedy_rows = [r for r in group_rows if r["greedy"]]
        result["greedy_accuracy"] = sum(r["correct"] for r in greedy_rows) / len(greedy_rows)
        total = len(group_rows)
        result["format_rate"] = sum(1 for r in group_rows if r["formatted"]) / total
        result["truncation_rate"] = sum(1 for r in group_rows if r["truncated"]) / total
        result["mean_length"] = sum(r["length"] for r in group_rows) / total
        return result

    out: dict[str, dict] = {}
    for ckpt in sorted(by_ckpt.keys()):
        ckpt_rows = by_ckpt[ckpt]
        by_fam: dict[str, list[dict]] = defaultdict(list)
        for r in ckpt_rows:
            by_fam[r["family"]].append(r)
        summary = aggregate(ckpt_rows)
        summary["by_family"] = {fam: aggregate(by_fam[fam]) for fam in sorted(by_fam.keys())}
        out[ckpt] = summary
    return out
