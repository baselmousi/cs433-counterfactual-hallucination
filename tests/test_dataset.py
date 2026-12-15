"""Tests for benchmark.dataset: normalization, sheet checks and batch1 records."""

import hashlib

import pytest

from benchmark import dataset as ds

# --- normalize_desc -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "norm"),
    [
        ("A cup.", "A cup."),
        ("  A   cup\n of tea  ", "A cup of tea."),
        ("a cup.", "A cup."),
        ("Dragon’s beard candy", "Dragon's beard candy."),
        ("A cup..", "A cup."),
        ("A cup. ", "A cup."),
        ("sjambok-style whip", "Sjambok-style whip."),
    ],
)
def test_normalize_desc(raw, norm):
    assert ds.normalize_desc(raw) == norm


# --- check_row ------------------------------------------------------------------------------


def sheet_row(**overrides):
    r = {"pair_id": "web-1", "set": "batch1", "include": "Include", "reason": None}
    for s in "AB":
        r |= {
            f"{s}_decision": "keep original",
            f"{s}_original": f"Original {s}.",
            f"{s}_final_description": f"Original {s}.",
        }
        r |= {f"{s}_{a}_edit": None for a in ds.ANNOTATORS}
    return r | overrides


def test_clean_row_passes():
    assert ds.check_row(sheet_row()) == []


def test_keep_original_ignores_case_whitespace_and_period():
    assert ds.check_row(sheet_row(A_final_description="original  a")) == []


def test_blank_decision():
    errs = ds.check_row(sheet_row(A_decision=None))
    assert errs == ["A: decision is None"]


def test_keep_original_but_text_differs():
    errs = ds.check_row(sheet_row(B_final_description="Something else."))
    assert errs == ["B: 'keep original' but final differs from original"]


def test_editor_version_must_match_an_edit():
    ok = sheet_row(A_decision="use editor's version", A_Rayane_edit="An edit.",
                   A_final_description="An edit.")
    assert ds.check_row(ok) == []
    bad = ok | {"A_final_description": "Text pasted from another pair."}
    assert ds.check_row(bad) == ["A: \"use editor's version\" but final matches no edit"]


def test_merged_accepts_any_text():
    r = sheet_row(A_decision="merged / rewritten", A_final_description="New text.")
    assert ds.check_row(r) == []


def test_empty_final_description():
    errs = ds.check_row(sheet_row(A_decision="merged / rewritten", A_final_description=None))
    assert errs == ["A: empty final description"]


def test_exclude_needs_no_reason():
    assert ds.check_row(sheet_row(include="Exclude")) == []
    assert ds.check_row(sheet_row(include="Exclude", reason="not a counterfactual")) == []


def test_exclude_allows_na_decision():
    r = sheet_row(include="Exclude", reason="x", B_decision="n/a (pair excluded)")
    assert ds.check_row(r) == []


def test_include_value_must_be_known():
    assert ds.check_row(sheet_row(include=None)) == ["include is None"]


def test_check_sheet_collects_by_pair():
    rows = [sheet_row(), sheet_row(pair_id="web-2", A_decision=None)]
    assert ds.check_sheet(rows) == {"web-2": ["A: decision is None"]}


def test_check_sheet_duplicate_pair_ids():
    with pytest.raises(ValueError, match="duplicate"):
        ds.check_sheet([sheet_row(), sheet_row()])


# --- batch1 records -------------------------------------------------------------------------

IMG_A = b"fake image A"
IMG_B = b"fake image B"
ORIG_SHA_A = hashlib.sha256(b"original scraped image A").hexdigest()
ORIG_SHA_B = hashlib.sha256(b"original scraped image B").hexdigest()
INDEX_HEADER = "filename,task_id,pair_id,side,label_studio_path,source_url,label\n"


def write_images(root, index_rows=None, raw=None, images=None):
    """Batch 1 images for web-1: data/images/, the raw display copies and their index.csv."""
    images = {"A": IMG_A, "B": IMG_B} if images is None else images
    raw = images if raw is None else raw
    if index_rows is None:
        index_rows = [f"web-1_{s}.jpg,1,web-1,{s},/data/upload/disp_{s}.jpg,,label"
                      for s in "AB"]
    (root / "data/images").mkdir(parents=True, exist_ok=True)
    (root / ds.BATCH1_IMAGES).mkdir(parents=True, exist_ok=True)
    for s, content in images.items():
        (root / f"data/images/web-1_{s}.jpg").write_bytes(content)
    for s, content in raw.items():
        (root / ds.BATCH1_IMAGES / f"web-1_{s}.jpg").write_bytes(content)
    (root / ds.BATCH1_IMAGES / "index.csv").write_text(INDEX_HEADER + "\n".join(index_rows))
    return root


@pytest.fixture
def b1root(tmp_path):
    return write_images(tmp_path)


def task(rv_a="Yes", rv_b="Yes"):
    data = {
        "pair_id": "web-1",
        "topic": "Topic",
        "label_A": "label a",
        "label_B": "label b",
        "description_A": "Original A.",
        "description_B": "Original B.",
        "rationale_A": ["r1", "r2"],
        "rationale_B": [],
        "rationale_boxes_A": [[0, 0, 10, 10], [5, 5, 20, 20]],
        "rationale_boxes_B": [],
        "source_url_A": "https://example.org/a.jpg",
        "source_url_B": "https://example.org/b.jpg",
        "image_sha256_A": ORIG_SHA_A,
        "image_sha256_B": ORIG_SHA_B,
        "image_plain_A": "/data/upload/disp_A.jpg",
        "image_plain_B": "/data/upload/disp_B.jpg",
        "label_check": {
            "A": {"verdict": "agree", "reason": ""},
            "B": {"verdict": "conflict", "reason": ""},
            "same_culture": False,
        },
    }
    result = [
        {"from_name": "rationale_valid_A", "type": "choices", "value": {"choices": [rv_a]}},
        {"from_name": "rationale_valid_B", "type": "choices", "value": {"choices": [rv_b]}},
        {"from_name": "description_A", "type": "textarea", "value": {"text": ["x"]}},
    ]
    return {"data": data, "annotations": [{"was_cancelled": False, "result": result}]}


def tasks(votes_a=("Yes", "Yes", "Yes"), votes_b=("No", "No", "No")):
    return {
        a: {"web-1": task(va, vb)}
        for a, va, vb in zip(ds.ANNOTATORS, votes_a, votes_b, strict=True)
    }


def sheet_row_b1(**overrides):
    base = sheet_row(topic="Topic", label_A="label a", label_B="label b",
                     agreement="unanimous (3/3)", trust_tier=None)
    return base | overrides


def test_batch1_record_fields(b1root):
    (rec,) = ds.batch1_records([sheet_row_b1()], tasks(), root=b1root)
    assert rec["pair_id"] == "web-1"
    assert rec["set"] == "batch1"
    assert rec["description_A"] == "Original A."
    assert rec["statement_A"] == "This image shows Original A."
    assert rec["rationale_A"] == ["r1", "r2"]
    assert rec["rationale_boxes_A"] == [[0, 0, 10, 10], [5, 5, 20, 20]]
    assert rec["rationale_B"] == []
    assert rec["rationale_valid_A"] is True
    assert rec["rationale_valid_B"] is False
    assert rec["label_conflict_A"] is False
    assert rec["label_conflict_B"] is True
    assert rec["source_url_A"] == "https://example.org/a.jpg"
    assert rec["in_unanimous_set"] is True
    assert rec["trust_tier"] is None
    assert rec["desc_has_culture_A"] is None
    assert rec["text_cue"] is None
    assert rec["pair_type"] is None
    assert list(rec) == ds.RECORD_FIELDS


def test_batch1_rationale_valid_needs_two_yes(b1root):
    t = tasks(votes_a=("Yes", "Partly", "Partly"), votes_b=("Yes", "Yes", "Partly"))
    (rec,) = ds.batch1_records([sheet_row_b1()], t, root=b1root)
    assert rec["rationale_valid_A"] is False
    assert rec["rationale_valid_B"] is True


def test_batch1_image_fields(b1root):
    (rec,) = ds.batch1_records([sheet_row_b1()], tasks(), root=b1root)
    assert rec["image_A"] == "data/images/web-1_A.jpg"
    assert "\\" not in rec["image_A"] + rec["image_B"]  # POSIX paths on every OS
    assert rec["image_source_A"] == rec["image_source_B"] == "labelstudio"
    # the hash of our own file (the display copy), not the task's original image
    assert rec["image_sha256_A"] == hashlib.sha256(IMG_A).hexdigest()
    assert rec["image_sha256_B"] == hashlib.sha256(IMG_B).hexdigest()


def test_batch1_missing_image(tmp_path):
    root = write_images(tmp_path, images={"A": IMG_A}, raw={"A": IMG_A, "B": IMG_B})
    assert ds.check_batch1([sheet_row_b1()], tasks(), root=root) == {
        "web-1": ["B: missing image data/images/web-1_B.jpg"]
    }
    with pytest.raises(ValueError, match="missing image"):
        ds.batch1_records([sheet_row_b1()], tasks(), root=root)


def test_batch1_image_not_in_index(tmp_path):
    root = write_images(tmp_path, index_rows=[
        "web-1_A.jpg,1,web-1,A,/data/upload/disp_A.jpg,,label"])
    assert ds.check_batch1([sheet_row_b1()], tasks(), root=root) == {
        "web-1": [f"B: web-1_B.jpg not in {ds.BATCH1_IMAGES}/index.csv"]
    }


def test_batch1_index_points_elsewhere(tmp_path):
    # A and B swapped in the index
    root = write_images(tmp_path, index_rows=[
        "web-1_A.jpg,1,web-1,A,/data/upload/disp_B.jpg,,label",
        "web-1_B.jpg,1,web-1,B,/data/upload/disp_A.jpg,,label"])
    assert ds.check_batch1([sheet_row_b1()], tasks(), root=root) == {"web-1": [
        "A: index.csv does not point to the task's display copy",
        "B: index.csv does not point to the task's display copy",
    ]}


def test_batch1_image_differs_from_raw_copy(tmp_path):
    root = write_images(tmp_path, raw={"A": IMG_A, "B": b"another image"})
    with pytest.raises(ValueError, match="image differs from"):
        ds.batch1_records([sheet_row_b1()], tasks(), root=root)


def test_batch1_excluded_rows_are_skipped(b1root):
    row = sheet_row_b1(include="Exclude")
    assert ds.batch1_records([row], tasks(), root=b1root) == []


def test_check_batch1_clean(b1root):
    assert ds.check_batch1([sheet_row_b1()], tasks(), root=b1root) == {}


def test_check_batch1_sheet_and_task_disagree(b1root):
    row = sheet_row_b1(label_A="another label", B_original="Other text.",
                       B_final_description="Other text.")
    assert ds.check_batch1([row], tasks(), root=b1root) == {
        "web-1": [
            "A: label differs from the Label Studio task",
            "B: original description differs from the Label Studio task",
        ]
    }


def test_check_batch1_pair_missing_for_an_annotator(b1root):
    t = tasks()
    del t["Rayane"]["web-1"]
    assert ds.check_batch1([sheet_row_b1()], t, root=b1root) == {
        "web-1": ["no task for Rayane"]
    }
