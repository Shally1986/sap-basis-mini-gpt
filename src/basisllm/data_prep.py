"""Download, audit, clean and split the SAP Basis Hugging Face dataset.

Only the parquet split with ``header`` / ``content`` columns is downloaded. The
repository's ``trans.csv`` file is deliberately never fetched because it contains
unrelated transaction-code listings and personal contact details.
"""

from __future__ import annotations

import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

import pandas as pd

DATASET_ID = "orkungedik/SAP-basis-dataset"
DATASET_REVISION = "e296c1d8d7d92cc58403fa32ad9ebb005f7b2ee1"
SOURCE_URL = (
    "https://huggingface.co/datasets/orkungedik/SAP-basis-dataset/resolve/main/"
    "data/train-00000-of-00001.parquet"
)
EXPECTED_ROWS = 3931
EXPECTED_PARQUET_BYTES = 4_100_941

EMAIL_RE = re.compile(r"[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}")
PHONE_CANDIDATE_RE = re.compile(r"(?<![\d.])(?:\+?\d[\d().\- ]{7,}\d)(?![\d.])")
HEADING_PREFIX_RE = re.compile(r"^#{1,6}\s*")
SECTION_NUMBER_RE = re.compile(r"^\d+(?:\.\d+)*[.)]?\s+")

QUESTION_TEMPLATES = (
    "How do I handle {title} in SAP Basis troubleshooting?",
    "SAP Basis troubleshooting: {title}",
    "What should I check for {title}?",
    "Explain {title} in an SAP Basis troubleshooting context.",
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def download_parquet(raw_dir: Path, force: bool = False) -> Path:
    """Download the public parquet shard into a local, gitignored directory."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "sap_basis_train.parquet"
    if dest.exists() and dest.stat().st_size > 1_000_000 and not force:
        print(f"[data] using cached parquet: {dest} ({dest.stat().st_size:,} bytes)")
        return dest
    print(f"[data] downloading {SOURCE_URL}")
    req = urllib.request.Request(SOURCE_URL, headers={"User-Agent": "basisllm-poc/0.1"})
    tmp = dest.with_suffix(".parquet.part")
    with urllib.request.urlopen(req, timeout=120) as resp, open(tmp, "wb") as out:
        while True:
            chunk = resp.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    print(f"[data] saved {dest} ({dest.stat().st_size:,} bytes)")
    return dest


def find_pii(text: str) -> list[str]:
    """Return PII categories found in text (never the matched values themselves)."""
    kinds: list[str] = []
    if EMAIL_RE.search(text):
        kinds.append("email")
    for match in PHONE_CANDIDATE_RE.finditer(text):
        candidate = match.group(0).strip()
        digits = sum(ch.isdigit() for ch in candidate)
        has_phone_shape = candidate.startswith("+") or any(ch in candidate for ch in "()-")
        if 10 <= digits <= 15 and has_phone_shape:
            kinds.append("phone")
            break
    return kinds


def clean_title(header: str) -> str:
    title = HEADING_PREFIX_RE.sub("", str(header).strip())
    title = re.sub(r"[\ue000-\uf8ff]", "", title)
    title = " ".join(title.split())
    return title.strip()


def display_title(header: str) -> str:
    """Short, readable title without markdown heading markers or section numbers."""
    title = clean_title(header)
    stripped = SECTION_NUMBER_RE.sub("", title).strip()
    return stripped or title


def group_key(header: str) -> str:
    """Group chunks by the first three section-number levels to keep related text together.

    Using three levels gives enough groups to make an approximately 80/10/10 split
    even though a handful of top-level chapters contain most of the rows.
    Non-numbered rows are grouped together as ``misc``.
    """
    raw = clean_title(header)
    m = re.match(r"^(\d+(?:\.\d+){0,2})", raw)
    if m:
        return m.group(1)
    return "misc"


def build_question(title: str, idx: int) -> str:
    title = " ".join(title.split()).strip()
    if title.endswith("?"):
        return title
    template = QUESTION_TEMPLATES[idx % len(QUESTION_TEMPLATES)]
    return template.format(title=title)


def clean_content(content: str, raw_header: str) -> str:
    """Normalise a content chunk and remove a duplicated leading heading line."""
    text = str(content).replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = text.split("\n")
    first_nonempty = next((i for i, line in enumerate(lines) if line.strip()), None)
    if first_nonempty is not None:
        first = lines[first_nonempty].strip()
        header_clean = clean_title(raw_header)
        if first.startswith("#"):
            first_plain = " ".join(SECTION_NUMBER_RE.sub("", clean_title(first)).split())
            header_plain = " ".join(SECTION_NUMBER_RE.sub("", header_clean).split())
            if first_plain == header_plain or first_plain.startswith(header_plain[:50]):
                lines = lines[first_nonempty + 1 :]
    text = "\n".join(line.rstrip() for line in lines).strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def _split_groups(records: list[dict], seed: int, val_frac: float = 0.1, test_frac: float = 0.1) -> dict[str, list[dict]]:
    """Group-aware split: whole section groups are assigned to train/val/test.

    Groups are visited from largest to smallest (with a deterministic shuffle for ties).
    Each group goes to whichever split has the largest remaining deficit relative to its
    target fraction, which gives a balanced split while keeping every group intact.
    """
    import random

    by_group: dict[str, list[dict]] = {}
    for r in records:
        by_group.setdefault(r["group"], []).append(r)
    total = len(records)
    targets = {"train": 1.0 - val_frac - test_frac, "val": val_frac, "test": test_frac}
    sizes = {"train": 0, "val": 0, "test": 0}

    rng = random.Random(seed)
    groups = list(by_group)
    rng.shuffle(groups)
    groups.sort(key=lambda g: -len(by_group[g]))

    assignment: dict[str, str] = {}
    for g in groups:
        n = len(by_group[g])
        deficits = {s: targets[s] * total - sizes[s] for s in ("train", "val", "test")}
        pick = max(("train", "val", "test"), key=lambda s: deficits[s])
        assignment[g] = pick
        sizes[pick] += n

    # Edge case: tiny datasets with fewer than three groups — still produce val/test when possible.
    if (not any(v == "val" for v in assignment.values()) or not any(v == "test" for v in assignment.values())) and len(groups) >= 3:
        ordered = list(groups)
        assignment = {g: "train" for g in ordered}
        assignment[ordered[-1]] = "val"
        assignment[ordered[-2]] = "test"

    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for g, rows in by_group.items():
        splits[assignment[g]].extend(rows)
    for name in splits:
        splits[name].sort(key=lambda r: (r["group"], r["source_index"]))
    return splits


def prepare_dataset(
    raw_path: Path,
    processed_dir: Path,
    reports_dir: Path,
    seed: int = 42,
) -> dict:
    """Clean the raw parquet, create prompt/response splits and write audit statistics."""
    df = pd.read_parquet(raw_path)
    if not {"header", "content"}.issubset(df.columns):
        raise ValueError(f"Expected columns header/content, found {list(df.columns)}")
    processed_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    stats: dict = {
        "dataset_id": DATASET_ID,
        "dataset_revision": DATASET_REVISION,
        "source_url": SOURCE_URL,
        "parquet_file": raw_path.name,
        "parquet_bytes": raw_path.stat().st_size,
        "parquet_sha256": sha256_file(raw_path),
        "excluded_files": [
            "trans.csv (not downloaded: unrelated transaction-code listings and personal contact details)",
            "dataset_en.csv / earlier revisions (not used)",
        ],
        "source_rows": int(len(df)),
        "source_columns": list(df.columns),
        "null_headers": int(df["header"].isna().sum()),
        "null_contents": int(df["content"].isna().sum()),
        "dropped_empty": 0,
        "dropped_short": 0,
        "dropped_pii": 0,
        "pii_drops_by_kind": {"email": 0, "phone": 0},
        "dropped_bad_title": 0,
        "dropped_duplicate": 0,
        "rows_after_cleaning": 0,
        "max_body_chars": None,
    }

    seen_hashes: set[str] = set()
    records: list[dict] = []
    for idx, row in df.iterrows():
        raw_header = "" if pd.isna(row["header"]) else str(row["header"])
        raw_content = "" if pd.isna(row["content"]) else str(row["content"])
        if not raw_header.strip() or not raw_content.strip():
            stats["dropped_empty"] += 1
            continue
        pii_kinds = find_pii(raw_header) + find_pii(raw_content)
        if pii_kinds:
            stats["dropped_pii"] += 1
            for kind in set(pii_kinds):
                stats["pii_drops_by_kind"][kind] = stats["pii_drops_by_kind"].get(kind, 0) + 1
            continue
        title = display_title(raw_header)
        if not title or len(title) < 3:
            stats["dropped_bad_title"] += 1
            continue
        body = clean_content(raw_content, raw_header)
        if len(body) < 80:
            stats["dropped_short"] += 1
            continue
        digest = hashlib.sha1(re.sub(r"\s+", " ", body).strip().lower().encode("utf-8")).hexdigest()
        if digest in seen_hashes:
            stats["dropped_duplicate"] += 1
            continue
        seen_hashes.add(digest)
        question = build_question(title, int(idx))
        records.append(
            {
                "id": f"row_{int(idx):05d}",
                "source_index": int(idx),
                "group": group_key(raw_header),
                "title": title,
                "prompt": question,
                "response": body,
            }
        )

    stats["rows_after_cleaning"] = len(records)
    splits = _split_groups(records, seed=seed)

    for split, rows in splits.items():
        out_path = processed_dir / f"{split}.jsonl"
        with open(out_path, "w", encoding="utf-8") as f:
            for r in rows:
                out = {k: v for k, v in r.items() if k != "source_index"}
                f.write(json.dumps(out, ensure_ascii=False) + "\n")

    body_chars = [len(r["response"]) for r in records]
    body_words = [len(r["response"].split()) for r in records]
    prompt_words = [len(r["prompt"].split()) for r in records]
    title_words = [len(r["title"].split()) for r in records]

    def _percentile(values: list[int], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        pos = (len(ordered) - 1) * p
        lo = int(pos)
        hi = min(lo + 1, len(ordered) - 1)
        return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))

    stats.update(
        {
            "seed": seed,
            "prompt_templates": list(QUESTION_TEMPLATES),
            "cleaning_rules": [
                "Download only data/train-00000-of-00001.parquet; never trans.csv",
                "Drop rows with empty header or content",
                "Drop rows containing email addresses or phone-shaped PII candidates",
                "Remove duplicated leading markdown heading from content",
                "Drop bodies shorter than 80 characters after cleaning",
                "Keep all body lengths, including large reference-table sections (no maximum character cap)",
                "Drop exact duplicates after whitespace/case normalisation",
                "Group-aware split by the first three section-number levels (numbered sections) or 'misc'",
            ],
            "split_counts": {k: len(v) for k, v in splits.items()},
            "split_fractions": {k: round(len(v) / max(1, len(records)), 4) for k, v in splits.items()},
            "split_groups_count": {k: len({r["group"] for r in v}) for k, v in splits.items()},
            "split_groups_sample": {k: sorted({r["group"] for r in v})[:12] for k, v in splits.items()},
            "group_counts": {k: v for k, v in sorted(Counter(r["group"] for r in records).items())},
            "chars": {
                "total_response": int(sum(body_chars)),
                "mean_response": round(sum(body_chars) / max(1, len(body_chars)), 1),
                "p50_response": _percentile(body_chars, 0.5),
                "p90_response": _percentile(body_chars, 0.9),
                "p95_response": _percentile(body_chars, 0.95),
                "p99_response": _percentile(body_chars, 0.99),
                "max_response": int(max(body_chars, default=0)),
            },
            "long_sections": {
                "over_12k_chars": int(sum(1 for c in body_chars if c > 12_000)),
                "over_24k_chars": int(sum(1 for c in body_chars if c > 24_000)),
                "max_chars": int(max(body_chars, default=0)),
            },
            "words": {
                "response_mean": round(sum(body_words) / max(1, len(body_words)), 1),
                "response_p95": _percentile(body_words, 0.95),
                "response_max": int(max(body_words, default=0)),
                "prompt_mean": round(sum(prompt_words) / max(1, len(prompt_words)), 1),
                "title_mean": round(sum(title_words) / max(1, len(title_words)), 1),
            },
            "top_groups": Counter(r["group"] for r in records).most_common(20),
            "sample_titles": [r["title"] for r in records[:10]],
        }
    )

    with open(reports_dir / "data_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)
        f.write("\n")
    return stats


def load_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows
