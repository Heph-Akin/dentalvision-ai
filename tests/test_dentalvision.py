import numpy as np
import pytest

import dentalvision as dv
from make_fake import make


def test_fdi_numbering():
    assert len(dv.FDI) == 32 and dv.FDI[0] == 11 and dv.FDI[-1] == 48


def test_perfect_and_empty_predictions_score_one_and_zero():
    truth = [(0, (0, 0, 10, 10)), (1, (20, 20, 30, 30))]
    perfect = [(c, 0.9, b) for c, b in truth]
    assert dv.map50([(truth, dv.match(truth, perfect))], 4)[0] == pytest.approx(1.0)
    assert dv.map50([(truth, [])], 4)[0] == 0.0


def test_duplicate_box_counts_as_false_positive():
    truth = [(0, (0, 0, 10, 10))]
    rows = dv.match(truth, [(0, 0.9, (0, 0, 10, 10)), (0, 0.8, (0, 0, 10, 10))])
    assert [r[2] for r in rows] == [True, False]


def test_split_is_disjoint_and_keeps_copies_together(tmp_path):
    make(tmp_path, n=20)
    records = dv.load_records(dv.find_annotations(tmp_path)["disease"], "disease")
    twin = dict(records[0], name="twin.png")
    splits = dv.split_records(records + [twin])
    names = [r["name"] for v in splits.values() for r in v]
    assert len(names) == len(set(names)) == 21
    where = [k for k, v in splits.items() for r in v if r["name"] in (records[0]["name"], "twin.png")]
    assert len(set(where)) == 1


def test_assign_fdi_uses_overlapping_tooth():
    teeth = [(0, 0.9, (0, 0, 10, 10)), (8, 0.9, (50, 0, 60, 10))]
    out = dv.assign_fdi([(1, 0.7, (51, 1, 59, 9)), (1, 0.5, (100, 100, 110, 110))], teeth)
    assert out[0][:2] == ("Caries", 21) and out[1][1] is None
