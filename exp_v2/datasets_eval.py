"""Frozen Hugging Face subsets and question-level benchmark metrics."""

from __future__ import annotations

import base64
import hashlib
import importlib
import io
import random
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from PIL import Image


def error_text(exc):
    return f"{type(exc).__name__}: {exc}"[:2000]


DATASETS = {
    "OCRBench": [("echo840/OCRBench", None, "test")],
    "DocVQA": [
        (repo, cfg, split)
        for repo in ("lmms-lab/DocVQA", "lmms-lab-encoder/DocVQA", "HuggingFaceM4/DocumentVQA")
        for cfg, split in (("DocVQA", "validation"), (None, "validation"), ("DocVQA", "val"), (None, "val"))
    ],
    "ChartQA": [
        (repo, None, "test")
        for repo in ("lmms-lab/ChartQA", "lmms-lab-encoder/ChartQA", "HuggingFaceM4/ChartQA")
    ],
    "TextVQA": [
        (repo, None, "validation")
        for repo in ("lmms-lab/textvqa", "facebook/textvqa", "lmms-lab-encoder/TextVQA")
    ],
    "CV-Bench-Count": [("nyu-visionx/CV-Bench", None, "test")],
    "MMBench": [("lmms-lab/MMBench_EN", None, "dev")],
}


@dataclass
class Sample:
    key: str
    question: str
    answers: list
    source: str
    category: str
    payload: object
    image_sha256: str = ""

    def image(self):
        if isinstance(self.payload, Image.Image):
            return self.payload.convert("RGB")
        if isinstance(self.payload, bytes):
            with Image.open(io.BytesIO(self.payload)) as im:
                return im.convert("RGB")
        with Image.open(self.payload) as im:
            return im.convert("RGB")


def pick(row, *keys):
    for key in keys:
        val = row.get(key)
        if val is not None and (not isinstance(val, str) or val.strip()):
            return val
    return None


def image_payload(row):
    image = pick(row, "image", "decoded_image", "image_bytes", "images")
    if isinstance(image, (list, tuple)) and len(image) == 1:
        image = image[0]
    if isinstance(image, dict):
        image = pick(image, "bytes", "path")
    if isinstance(image, str) and (image.startswith("data:image") or len(image) > 512):
        image = base64.b64decode(image.split(",")[-1], validate=False)
    if not isinstance(image, (bytes, str, Path, Image.Image)):
        raise TypeError(f"Unsupported image field: {type(image)}")
    return image


def rgb_digest(decoded):
    digest = hashlib.sha256(str(decoded.size).encode())
    digest.update(decoded.tobytes())
    return digest.hexdigest()


def parse_sample(row, i, ds):
    question = pick(row, "question", "query", "text")
    answers = pick(row, "answers", "answer", "label", "target", "gt_answers")
    if isinstance(answers, dict):
        answers = pick(answers, "text", "answer", "answers")
    if not isinstance(answers, (list, tuple)):
        answers = [answers]
    answers = [str(a).strip() for a in answers if a is not None and str(a).strip()]
    if not question or not answers:
        raise ValueError("Missing question or ground truth")
    if ds == "MMBench":
        opts = [
            (c, str(row[c]))
            for c in "ABCDE"
            if row.get(c) is not None and str(row[c]).lower() not in ("", "nan", "none")
        ]
        if not opts or answers[0].upper() not in dict(opts):
            raise ValueError("Missing option labels or answer")
        hint = row.get("hint")
        question = "\n".join(
            ([str(hint)] if hint and str(hint).lower() != "nan" else [])
            + [question]
            + [f"{k}. {v}" for k, v in opts]
            + ["Answer with the option letter only."]
        )
    elif ds == "CV-Bench-Count":
        if str(row.get("task", "")).lower() != "count":
            raise ValueError("Outside the Count subset")
        choices = row["choices"]
        letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"[: len(choices)]
        answers = [a.strip("() ").upper() for a in answers]
        if not choices or any(a not in list(letters) for a in answers):
            raise ValueError("Invalid CV-Bench answer")
        question = "\n".join(
            [
                question,
                *(f"({k}) {v}" for k, v in zip(letters, choices)),
                "Answer with the option letter only.",
            ]
        )
    else:
        question += "\nAnswer with just the answer."
    image = image_payload(row)
    sample = Sample(
        str(i),
        question,
        answers,
        str(row.get("dataset", "")),
        str(pick(row, "question_type", "task", "type", "category") or ""),
        image,
    )
    with sample.image() as decoded:
        # Hash decoded RGB and size, so changes to image content invalidate resume.
        sample.image_sha256 = rgb_digest(decoded)
    return sample


def sample_order(dataset, ds, seed):
    rng = random.Random(seed)
    indices = list(range(len(dataset)))
    rng.shuffle(indices)
    if ds == "CV-Bench-Count":
        tasks = dataset.select_columns(["task"])[:]["task"]
        return [i for i in indices if str(tasks[i]).lower() == "count"]
    if ds != "OCRBench":
        return indices
    # Stratified sampling without loading the full image column. Select proportional
    # deficits sequentially, so every prefix (24, 60, 120) remains stratified.
    cols = [k for k in ("dataset", "question_type") if k in dataset.column_names]
    if not cols:
        cols = [k for k in ("category", "type") if k in dataset.column_names]
    if not cols:
        raise ValueError("OCRBench has no stratification columns")
    metadata = dataset.select_columns(cols)[:]
    buckets = defaultdict(list)
    for i in indices:
        buckets[tuple(metadata[c][i] for c in cols)].append(i)
    sizes = {k: len(b) for k, b in buckets.items()}
    used = dict.fromkeys(buckets, 0)
    order = []
    for n in range(1, len(indices) + 1):
        key = max((k for k, b in buckets.items() if b), key=lambda k: n * sizes[k] / len(indices) - used[k])
        order.append(buckets[key].pop())
        used[key] += 1
    return order


def open_split(repo, config, split):
    """Materialize only the selected split and keep its encoded images on disk."""
    from datasets import Image as HFImage
    from datasets import load_dataset, load_dataset_builder

    builder = load_dataset_builder(repo, config)
    files = builder.config.data_files or {}
    if builder.info.builder_name == "parquet" and files:
        # load_dataset(repo, split=...) can prepare every train shard before
        # returning validation. Only materialize this split on the overnight VM.
        if split not in files:
            raise ValueError(f"Missing {split} split, available: {list(files)}")
        dataset = load_dataset(
            "parquet",
            data_files={split: list(files[split])},
            features=builder.info.features,
            split=split,
        )
    else:
        dataset = load_dataset(repo, config, split=split)
    for field, feature in dataset.features.items():
        if isinstance(feature, HFImage):
            dataset = dataset.cast_column(field, HFImage(decode=False))
    return dataset


def load_samples(ds, count, seed):
    errors = []
    if count == 0:
        return [], {"repo": "disabled", "requested": 0}
    try:
        importlib.import_module("datasets")  # Check once before trying any mirrors.
    except ImportError as exc:
        return [], {"repo": "unavailable", "errors": [error_text(exc)]}
    best, best_info = [], {}
    for repo, config, split in DATASETS[ds]:
        try:
            dataset = open_split(repo, config, split)
            ordered = sample_order(dataset, ds, seed)
            samples, bad = [], []
            for i in ordered:
                try:
                    samples.append(parse_sample(dataset[i], i, ds))
                except Exception as exc:  # Isolate corrupt source rows.
                    if len(bad) < 10:
                        bad.append([i, error_text(exc)])
                    continue
                if len(samples) == count:
                    break
            info = {
                "repo": repo,
                "config": config,
                "split": split,
                "fingerprint": dataset._fingerprint,
                "requested": count,
                "loaded": len(samples),
                "rejected_examples": bad,
            }
            if len(samples) == count:
                return samples, dict(info, prior_errors=errors)
            if len(samples) > len(best):
                best, best_info = samples, info
            errors.append(f"{repo}/{config}/{split}: only {len(samples)} usable samples")
        except Exception as exc:  # noqa: BLE001 -- try the next dataset mirror and preserve the error
            errors.append(f"{repo}/{config}/{split}: {error_text(exc)}")
    return best, dict(best_info or {"repo": "unavailable"}, errors=errors)


def edit_distance(a, b):
    row = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        out = [i]
        for j, cb in enumerate(b, 1):
            out.append(min(row[j] + 1, out[-1] + 1, row[j - 1] + (ca != cb)))
        row = out
    return row[-1]


_FULLWIDTH = {i: i - 0xFEE0 for i in range(0xFF01, 0xFF5F)}
_FULLWIDTH[0x3000] = ord(" ")


_CHOICE = r"(?:\([a-z]\)|\[[a-z]\]|[a-z](?=$|[.)\]:-]|\s+-|!+$))"
_LEADING_CHOICE = re.compile(_CHOICE, re.IGNORECASE | re.ASCII)
# An explicit option can be followed by an explanation. After "answer is",
# a bare "a" followed by words can instead be an English article.
_EXPLICIT_CHOICE = re.compile(
    rf"\b(?:option\s+({_CHOICE}|[a-z]\b)|answer(?:\s+is\s+|\s*:\s*)({_CHOICE}|[b-z]\b))",
    re.IGNORECASE | re.ASCII,
)


def extract_choice_letter(prediction):
    """Return the uppercase option label, or None for an unlabelled answer."""
    prediction = prediction.strip()
    match = _LEADING_CHOICE.match(prediction)
    if match:
        return match[0].strip("()[]").upper()
    match = _EXPLICIT_CHOICE.search(prediction)
    return (match[1] or match[2]).strip("()[]").upper() if match else None


def score_answer(ds, prediction, sample):
    """Best matching reference, with the OCRBench handwritten-math exception.

    ANLS retains similarity >= 0.5. ChartQA follows its relaxed evaluator,
    including percentage normalization and its exact-string fallback for zero.
    """

    if ds in ("MMBench", "CV-Bench-Count"):
        choice = extract_choice_letter(prediction)
        return float(any(choice == gold.strip().upper() for gold in sample.answers))
    if ds == "TextVQA":
        prediction = normalize_vqa(prediction)
        count = sum(normalize_vqa(a) == prediction for a in sample.answers)
        return min(1.0, count / 3)

    def correct(gold):
        a, p = gold.strip().lower(), prediction.strip().lower()
        if ds == "OCRBench":
            if sample.source.lower() == "hme100k":
                return "".join(gold.split()) in "".join(prediction.split())
            return a.translate(_FULLWIDTH).replace("\n", " ") in p.translate(_FULLWIDTH).replace("\n", " ")
        if ds == "DocVQA":
            dist = edit_distance(" ".join(a.split()), " ".join(p.split())) / max(
                len(gold.upper()), len(prediction.upper()), 1
            )
            return 1 - dist if dist <= 0.5 else 0.0
        if ds == "ChartQA":

            def numeric(s):
                return float(s[:-1]) / 100 if s.endswith("%") else float(s)

            try:
                target = numeric(a)
                if target:
                    return abs(numeric(p) - target) <= abs(target) * 0.05
            except ValueError:
                pass
            return a == p
        raise ValueError(ds)

    return float(max(correct(gold) for gold in sample.answers))


def sample_manifest(samples):
    return [
        {
            "id": s.key,
            "image_sha256": s.image_sha256,
            "source": s.source,
            "category": s.category,
            "question": s.question,
            "answers": s.answers,
        }
        for s in samples
    ]


# VQA answer processing (EvalAI punctuation, digits, articles and contractions).
_NUMBERS = dict(zip("zero one two three four five six seven eight nine ten".split(), map(str, range(11))))
_NUMBERS["none"] = "0"
_CONTRACTED = """ain't aren't can't could've couldn't couldn't've didn't doesn't don't hadn't hadn't've
hasn't haven't he'd he'd've he's how'd how'll how's isn't it'd it'd've it'll let's ma'am mightn't
mightn't've might've mustn't must've needn't not've o'clock oughtn't shan't she'd she'd've she's shouldn't
shouldn't've somebody'd've somebody'll somebody's someone'd someone'd've someone'll someone's something'd
something'd've something'll that's there'd there'd've there're there's they'd they'd've they'll they're
they've 'twas wasn't we'd've we've weren't what'll what're what's what've when's where'd where's where've
who'd who'd've who'll who's who've why'll why're why's won't would've wouldn't wouldn't've y'all y'all'll
y'all'd've you'd you'd've you'll you're you've""".split()
_CONTRACTIONS = {word.replace("'", ""): word for word in _CONTRACTED}
for _word in _CONTRACTED:
    if _word.count("'") >= 2:
        _CONTRACTIONS[_word.replace("'", "", 1)] = _word
        _prefix, _suffix = _word.rsplit("'", 1)
        _CONTRACTIONS[_prefix + _suffix] = _word


def normalize_vqa(text):
    text = " ".join(text.lower().split())
    result = text
    comma_number = re.search(r"\d,\d", text)
    for mark in ';/"[]{}()=+\\_-><@\x60,?!':
        remove = comma_number or mark + " " in text or " " + mark in text
        result = result.replace(mark, "" if remove else " ")
    result = re.sub(r"\.(?!\d)", "", result)
    words = [_NUMBERS.get(w, w) for w in result.split() if w not in ("a", "an", "the")]
    return " ".join(_CONTRACTIONS.get(w, w) for w in words)
