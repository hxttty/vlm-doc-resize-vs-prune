"""Freeze page identities before loading a model or scoring a question."""

from __future__ import annotations

import hashlib
import itertools
import json
from collections import Counter

import numpy as np
from PIL import Image

from .adapters import require
from .checkpoints import freeze, read
from .datasets_eval import (
    Sample,
    image_payload,
    load_samples,
    open_split,
    parse_sample,
    rgb_digest,
    sample_manifest,
    sample_order,
)
from .litmus_suite import MAIN, NIGHT, SEED, original_grid

TASKS = ("DocVQA", "ChartQA", "OCRBench", "TextVQA")
OCR_CATEGORIES = {
    **dict.fromkeys(
        (
            "Regular Text Recognition",
            "Irregular Text Recognition",
            "Artistic Text Recognition",
            "Handwriting Recognition",
            "Digit String Recognition",
            "Non-Semantic Text Recognition",
        ),
        50,
    ),
    "Scene Text-centric VQA": 200,
    "Doc-oriented VQA": 200,
    "Key Information Extraction": 200,
    "Handwritten Mathematical Expression Recognition": 100,
}
# SHA-256 of canonical ordered rows, including RGB digest, prompt, category and answers.
# Every other archived stage is a prefix of these populations.
NIGHT_ROWS = {
    "DocVQA": (200, "b0211c5f436b3f78016e62ca0323e7197b5d4114e38bd386b5fa91a8e4e52def"),
    "ChartQA": (200, "98306679ab91e666dac905c7f0d77d44b4393925b8e8bba20c420a474c05c29f"),
    "OCRBench": (400, "6823a8432d581cefaf47c73b9864b86ccf7bb0ace7459f7a80ddb5fede868ecb"),
    "TextVQA": (200, "d212f84fc4f32af730933fbe129f9b2f0d4d1c51dfffef89712bbafd49473a7c"),
    "MMBench": (200, "06d3860391a9f08bd7cb61ecff921dce56a239fc1c85ce900b74ab6b85470239"),
    "CV-Bench-Count": (120, "bd694348fa2cb067c69726b0490b90854ccfbcddaf7ae454d37764369d616106"),
}


def digest(obj):
    data = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode()).hexdigest()


def load_legacy(root):
    main, union = {}, {}
    for ds, (count, checksum) in NIGHT_ROWS.items():
        path = root / NIGHT / MAIN / ds / "manifest.json"
        manifest = read(path)
        if manifest is None:
            samples, source = load_samples(ds, count, SEED)
            manifest = {k: source.get(k) for k in ("repo", "config", "split", "fingerprint")}
            manifest.update(seed=SEED, requested=count, rows=sample_manifest(samples))
        require(
            manifest["seed"] == SEED and digest(manifest["rows"]) == checksum,
            f"{ds} legacy reconstruction differs from the archived night-01 rows",
        )
        main[ds] = manifest
        union[ds] = {r["id"]: r["image_sha256"] for r in manifest["rows"]}
    for path in sorted(root.glob("clearexit-v2-*/*/*/manifest.json")):
        ds = path.parent.name
        if ds not in union:
            continue
        for row in read(path)["rows"]:
            previous = union[ds].setdefault(row["id"], row["image_sha256"])
            require(previous == row["image_sha256"], f"Conflicting legacy ID in {path}")
    return main, union


def block_density(image):
    """Mean local luminance range in 8×8 blocks of a 128×128 grayscale thumbnail."""
    thumb = image.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    blocks = np.asarray(thumb).reshape(16, 8, 16, 8)
    return float((blocks.max((1, 3)) - blocks.min((1, 3))).mean() / 255)


class Catalog:
    """Cache small geometry records. Encoded images stay in the memory-mapped HF split."""

    def __init__(self, processor, main):
        self.processor = processor
        self.splits, self.images, self.order, self.sources, self.cache = {}, {}, {}, {}, {}
        self.encoded_geometry = {}
        sources = {ds: tuple(main[ds][k] for k in ("repo", "config", "split")) for ds in TASKS}
        sources["ChartQA_val"] = ("HuggingFaceM4/ChartQA", None, "val")
        for source, (repo, config, split) in sources.items():
            data = open_split(repo, config, split)
            field = next(
                k for k in ("image", "decoded_image", "image_bytes", "images") if k in data.column_names
            )
            self.splits[source] = data
            self.images[source] = data.select_columns([field])
            if source == "OCRBench":
                category = next(k for k in ("question_type", "type", "category") if k in data.column_names)
                tags = data.select_columns([category, "dataset"])[:]
                require(
                    Counter(tags[category]) == OCR_CATEGORIES, "Official OCRBench v1 category census changed"
                )
                self.ocr_tags = list(zip(tags[category], tags["dataset"], strict=True))
            self.order[source] = sample_order(data, source, SEED)
            self.sources[source] = dict(
                repo=repo, config=config, split=split, fingerprint=data._fingerprint, size=len(data)
            )

    def image(self, row):
        payload = image_payload(self.images[row["source"]][int(row["id"])])
        image = Sample("", "", [], "", "", payload).image()
        require(rgb_digest(image) == row["image_sha256"], "Calibration or diagnostic image changed")
        return image

    def sample(self, row):
        i = int(row["id"])
        sample = parse_sample(self.splits[row["source"]][i], i, row["dataset"])
        require(sample.image_sha256 == row["image_sha256"], f"Page content drift at {row['source']}/{i}")
        if "legacy_prompt_digest" in row:
            require(
                digest(sample_manifest([sample])[0]) == row["legacy_prompt_digest"],
                f"Legacy prompt, references or category changed at {row['source']}/{i}",
            )
        return sample

    def record(self, source, i):
        key = source, i
        if key not in self.cache:
            row = dict(source=source, dataset=source.removesuffix("_val"), id=str(i))
            if source == "OCRBench":
                row["category"], row["dataset_name"] = self.ocr_tags[i]
            payload = image_payload(self.images[source][i])
            # DocVQA repeats the same encoded scan for several questions. Reuse
            # its geometry; the frozen identity is always the decoded RGB hash.
            encoded = hashlib.sha256(payload).digest() if isinstance(payload, bytes) else None
            geometry = self.encoded_geometry.get(encoded)
            if geometry is None:
                with Sample("", "", [], "", "", payload).image() as im:
                    geometry = self.geometry(im)
                if encoded is not None:
                    self.encoded_geometry[encoded] = geometry
            self.cache[key] = dict(row, **geometry)
        return self.cache[key]

    def geometry(self, im):
        from transformers.models.got_ocr2.image_processing_got_ocr2 import get_optimal_tiled_canvas

        h, w = original_grid(self.processor, im)
        canvas = get_optimal_tiled_canvas((im.height, im.width), (448, 448), 1, 12)
        blocks = canvas[0] * canvas[1]
        return dict(
            image_sha256=rgb_digest(im),
            image_size=list(im.size),
            native_qwen4_n=h * w,
            native_internvl3_tiles=blocks + (blocks > 1),
            block_contrast_density=block_density(im),
        )

    def records(self, source):
        return (self.record(source, i) for i in self.order[source])


def interleave(groups):
    return [r for cycle in itertools.zip_longest(*groups) for r in cycle if r is not None]


def select_panels(catalog, legacy, legacy_400=None):
    """Select on geometry and image identity only. All iterators have a frozen seed/order."""
    used = {sha for entries in legacy.values() for sha in entries.values()}
    ocr = list(catalog.records("OCRBench"))
    require(
        len(ocr) == 1000 and {r["id"] for r in ocr} == {str(i) for i in range(1000)},
        "OCRBench v1 must have all 1,000 source row IDs",
    )
    ocr_hashes = {r["image_sha256"] for r in ocr}

    def take(stream, count, accept=lambda r: True, *, allow_short=False):
        found = []
        for row in stream:
            sha, source = row["image_sha256"], row["source"]
            if (
                sha in used
                or row["id"] in legacy.get(source, {})
                or (source != "OCRBench" and sha in ocr_hashes)
                or not accept(row)
            ):
                continue
            found.append(row)
            used.add(sha)
            if len(found) == count:
                break
        require(
            allow_short or len(found) == count, f"Insufficient distinct unseen images: {len(found)}/{count}"
        )
        return found

    def large(r):
        return r["native_qwen4_n"] > 4096

    big = take(catalog.records("DocVQA"), 48, large, allow_short=True)
    other = take(catalog.records("DocVQA"), 80 - len(big), lambda r: not large(r))
    doc = interleave((big, other))
    groups = [doc, take(catalog.records("ChartQA"), 24), take(ocr, 32), take(catalog.records("TextVQA"), 24)]
    # Distribute all strata through the entire workload, including the first 16 timed pages.
    ranked = [(j / len(group), i, row) for i, group in enumerate(groups) for j, row in enumerate(group)]
    panel = [row for _, _, row in sorted(ranked, key=lambda item: item[:2])]
    extra = take(catalog.records("DocVQA"), 80, large, allow_short=True)
    cal = interleave(
        [
            take(catalog.records(source), n)
            for source, n in (("DocVQA", 22), ("ChartQA_val", 21), ("TextVQA", 21))
        ]
    )
    factorial = []
    for lo, hi in ((257, 512), (513, 1024)):

        def within(r):
            return lo <= r["native_qwen4_n"] <= hi

        selected = [r for r in panel if within(r)][:64]
        if len(selected) < 64:
            stream = itertools.chain.from_iterable(
                catalog.records(ds) for ds in ("OCRBench", "ChartQA", "TextVQA", "DocVQA")
            )
            selected += take(stream, 64 - len(selected), within)
        factorial.extend(selected)
    stability = interleave([group[:8] for group in groups])
    # The historical 400 are a named cohort. Other archived OCR pages still
    # participate in exclusion even if their IDs lie outside this cohort.
    old_ids = legacy["OCRBench"] if legacy_400 is None else legacy_400
    old_images = set(old_ids.values())
    official = [
        dict(
            r,
            in_legacy_400=r["id"] in old_ids,
            in_fresh_600=r["id"] not in old_ids,
            image_disjoint_from_legacy_400=r["image_sha256"] not in old_images,
        )
        for r in ocr
    ]
    require(sum(r["in_legacy_400"] for r in official) == 400, "Invalid OCRBench legacy subset")
    sets = dict(
        panel_160=panel,
        docvqa_tail_extra=extra,
        cal_64=cal,
        factorial_128=factorial,
        replay_32=stability,
        attribution_96=doc + groups[2][:16],
        ocrbench_1000=official,
    )
    return sets


def frozen_panels(folder, catalog, main, legacy):
    identity = dict(
        seed=SEED,
        sources=catalog.sources,
        legacy_sha256=digest(legacy),
        density="Mean luminance range in 8x8 blocks of a bilinear 128x128 grayscale thumbnail",
        calibration="Image column only: 22 DocVQA validation, 21 ChartQA val, 21 TextVQA validation. "
        "Excluded all OCRBench-1000, legacy, panel and extra-tail RGB hashes.",
    )
    freeze(folder / "sources.json", identity)
    index = read(folder / "index.json")
    if index is not None:
        sets = {name: read(folder / (name + ".json")) for name in index["digests"]}
        require(
            all(rows is None or digest(rows) == index["digests"][name] for name, rows in sets.items()),
            "Frozen panel checkpoint changed",
        )
        if all(rows is not None for rows in sets.values()):
            return sets
        # Object storage can restore an index ahead of a member. Reconstruct and
        # compare every digest with the frozen index before accepting this cohort.
    for ds in TASKS:
        for row in main[ds]["rows"]:
            require(
                catalog.record(ds, int(row["id"]))["image_sha256"] == row["image_sha256"],
                f"Source indices for {ds} no longer match night-01",
            )
    old_ocr = {r["id"]: r["image_sha256"] for r in main["OCRBench"]["rows"]}
    sets = select_panels(catalog, legacy, old_ocr)
    sets["legacy_32"] = interleave(
        [
            [
                dict(catalog.record(ds, int(r["id"])), legacy_prompt_digest=digest(r))
                for r in main[ds]["rows"][:8]
            ]
            for ds in TASKS
        ]
    )
    digests = {k: digest(v) for k, v in sets.items()}
    require(index is None or digests == index["digests"], "Reconstructed panel differs from its frozen index")
    for name, rows in sets.items():
        freeze(folder / (name + ".json"), rows)
    high = sum(r["dataset"] == "DocVQA" and r["native_qwen4_n"] > 4096 for r in sets["panel_160"])
    tail = len(sets["docvqa_tail_extra"])
    counts = dict(panel_high=high, extra_requested=80, extra_found=tail, exhausted_validation=tail < 80)
    print(f"Unseen high-N DocVQA pages: {high} panel, {tail}/80 extra; exhausted={tail < 80}", flush=True)
    freeze(folder / "index.json", dict(digests=digests, tail=counts))
    return sets
