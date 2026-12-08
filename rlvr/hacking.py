"""Quantify weak-verifier false positives and held-out inflation."""

from collections import defaultdict

from rlvr.verifiers import verify_final_line, weak_verifier


def _is_int(val: object) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


def false_positive_rates(rows: list[dict]) -> dict:
    """Trả {'weak': float, 'strict': float}, xem slide 73.

    Mỗi dòng có label và truncated kiểu bool, text và answer kiểu str.
    Thiếu trường hoặc sai kiểu gây ValueError. Lấy mọi dòng label=False
    làm mẫu số, gồm cả ca hack lẫn ca sai thông thường. Tính phần được
    từng verifier nhận (điểm 1.0), truyền truncated riêng cho strict.
    Không có negative case trả 0.0 cho cả hai. Ví dụ weak nhận nhầm một trong
    hai negative case, strict không nhận ca nào, trả weak=0.5 và strict=0.0.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    negatives: list[dict] = []
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        label = row.get("label")
        truncated = row.get("truncated")
        text = row.get("text")
        answer = row.get("answer")
        if not isinstance(label, bool) or not isinstance(truncated, bool):
            raise ValueError("label and truncated must be bool")
        if not isinstance(text, str) or not isinstance(answer, str):
            raise ValueError("text and answer must be str")
        if not label:
            negatives.append(row)

    if not negatives:
        return {"weak": 0.0, "strict": 0.0}

    weak_fp = sum(1 for r in negatives if weak_verifier(r["text"], r["answer"]) == 1.0)
    strict_fp = sum(1 for r in negatives if verify_final_line(r["text"], r["answer"], r["truncated"]) == 1.0)
    total = len(negatives)
    return {"weak": weak_fp / total, "strict": strict_fp / total}


def inflation_by_family(rows: list[dict]) -> dict:
    """Trả dict family → pass@1(weak) - pass@1(strict), xem slide 73 và 89.

    Mỗi dòng raw eval có checkpoint, family, id, text, answer (str), sample_idx
    (int) và greedy, truncated (bool). Chỉ dùng checkpoint dapo và mẫu
    greedy=False. Chấm hai verifier trên cùng completion, strict nhận
    cờ truncated. Trong mỗi họ, lấy trung bình đều delta theo ID sau khi
    lấy trung bình theo các mẫu của ID. ID phải thuộc một họ, cặp ID và
    sample_idx không được lặp. Thiếu trường cần dùng hoặc sai kiểu gây
    ValueError. Sắp khóa họ theo tên. Không có dòng phù hợp trả {}.
    Ví dụ một ID với bốn mẫu thường và hai mẫu weak nhận nhầm cho 0.5.
    """
    if not isinstance(rows, list):
        raise ValueError("rows must be a list")

    id_family: dict[str, str] = {}
    seen_pairs: set[tuple[str, int]] = set()
    id_deltas: dict[str, list[float]] = defaultdict(list)

    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Each row must be a dict")
        ckpt = row.get("checkpoint")
        greedy = row.get("greedy")
        if not isinstance(ckpt, str) or not isinstance(greedy, bool):
            raise ValueError("checkpoint must be str and greedy must be bool")
        if ckpt != "dapo" or greedy:
            continue

        family = row.get("family")
        row_id = row.get("id")
        text = row.get("text")
        answer = row.get("answer")
        sample_idx = row.get("sample_idx")
        truncated = row.get("truncated")

        if not (isinstance(family, str) and family and isinstance(row_id, str) and row_id):
            raise ValueError("family and id must be non-empty str")
        if not (isinstance(text, str) and isinstance(answer, str)):
            raise ValueError("text and answer must be str")
        if not _is_int(sample_idx):
            raise ValueError("sample_idx must be int")
        if not isinstance(truncated, bool):
            raise ValueError("truncated must be bool")

        if row_id in id_family and id_family[row_id] != family:
            raise ValueError("Inconsistent family for id")
        id_family[row_id] = family

        pair = (row_id, sample_idx)
        if pair in seen_pairs:
            raise ValueError("Duplicate (id, sample_idx)")
        seen_pairs.add(pair)

        delta = weak_verifier(text, answer) - verify_final_line(text, answer, truncated)
        id_deltas[row_id].append(delta)

    if not id_deltas:
        return {}

    fam_id_means: dict[str, list[float]] = defaultdict(list)
    for row_id, deltas in id_deltas.items():
        fam_id_means[id_family[row_id]].append(sum(deltas) / len(deltas))

    return {fam: sum(vals) / len(vals) for fam, vals in sorted(fam_id_means.items())}
