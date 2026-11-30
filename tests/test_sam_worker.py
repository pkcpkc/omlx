# SPDX-License-Identifier: Apache-2.0
"""Tests for the sam plugin's worker: segmenting everything from a grid of points (no model loaded)."""

import base64
import io
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("PIL")
np = pytest.importorskip("numpy")

PLUGINS = Path(__file__).resolve().parents[1] / "omlx" / "plugins"
sys.path[:0] = [str(PLUGINS / "_worker"), str(PLUGINS / "sam")]

import worker  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from omlx_worker import Jobs  # noqa: E402
from PIL import Image  # noqa: E402


def test_grid_points_are_cell_centres_row_by_row():
    assert worker.grid_points(2, 100, 50) == [[25, 12.5], [75, 12.5], [25, 37.5], [75, 37.5]]


def _logits(rows: list[str]) -> torch.Tensor:
    """A 4x4 logit map from rows of 'x' (5: surely inside), 'e' (0.5: barely inside), '.' (-5)."""
    value = {"x": 5.0, "e": 0.5, ".": -5.0}
    return torch.tensor([[value[c] for c in row] for row in rows])


def test_candidates_filter_on_iou_stability_and_area():
    solid = _logits(["xx..", "xx..", "....", "...."])  # 25 %, stable
    shaky = _logits(["ee..", "ee..", "....", "...."])  # 25 %, nothing above +1
    tiny = _logits(["x...", "....", "....", "...."])  # 6 %
    whole = _logits(["xxxx", "xxxx", "xxxx", "xxxx"])  # 100 %
    logits = torch.stack([solid, solid, shaky, tiny, whole])
    ious = torch.tensor([0.9, 0.5, 0.9, 0.9, 0.9])
    keep = worker.candidates(logits, ious, 0.7, 0.85, 0.1, 0.85)
    assert keep.tolist() == [True, False, False, False, False]


def test_distinct_low_res_keeps_the_best_of_each_overlap_and_nested_masks():
    big = torch.zeros(4, 4, dtype=torch.bool)
    big[:, :3] = True
    same = big.clone()
    same[3, 2] = False  # IoU 11/12 with big
    part = torch.zeros(4, 4, dtype=torch.bool)
    part[:2, :2] = True  # inside big, IoU 4/12
    empty = torch.zeros(4, 4, dtype=torch.bool)
    masks = torch.stack([same, big, part, empty])
    scores = torch.tensor([0.8, 0.9, 0.7, 0.99])
    assert worker.distinct_low_res(masks, scores, limit=10) == [1, 2]
    assert worker.distinct_low_res(masks, scores, limit=1) == [1]


class _StubSegmenter:
    """Answers like Sam3Segmenter without a model, recording which mode ran."""

    def __init__(self):
        self.jobs = Jobs("sam")
        self.model_dir = "stub"
        self.calls: list[tuple] = []

    def health(self):
        return {}

    def instances(self, image, prompts, threshold, mask_threshold, job_id):
        self.calls.append(("instances", prompts))
        mask = np.zeros((image.height, image.width), bool)
        mask[0, 0] = True
        return [(prompts[0], mask, 0.9)]

    def everything(self, image, points_per_side, iou, stability, min_area, max_area, limit, job_id):
        self.calls.append(("everything", points_per_side, iou, stability, min_area, max_area, limit))
        mask = np.zeros((image.height, image.width), bool)
        mask[1:3, 2:4] = True
        return [("", mask, 0.8)]


def _png() -> str:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def test_no_prompts_segments_everything():
    stub = _StubSegmenter()
    client = TestClient(worker.create_app(stub))
    answer = client.post("/v1/images/segmentations", json={"image": _png(), "prompts": [" "], "points_per_side": 8})
    assert answer.status_code == 200
    assert stub.calls == [("everything", 8, 0.7, 0.85, 0.01, 0.85, 48)]
    (found,) = answer.json()["instances"]
    assert (found["prompt"], found["box"]) == ("", [2, 1, 2, 2])

    answer = client.post("/v1/images/segmentations", json={"image": _png()})
    assert answer.status_code == 200 and stub.calls[-1][0] == "everything"


def test_prompts_search_by_name():
    stub = _StubSegmenter()
    answer = TestClient(worker.create_app(stub)).post(
        "/v1/images/segmentations", json={"image": _png(), "prompts": ["car"]}
    )
    assert answer.status_code == 200
    assert stub.calls == [("instances", ["car"])]
    assert answer.json()["instances"][0]["prompt"] == "car"


def test_min_area_above_max_area_is_refused():
    answer = TestClient(worker.create_app(_StubSegmenter())).post(
        "/v1/images/segmentations", json={"image": _png(), "min_area": 0.5, "max_area": 0.2}
    )
    assert answer.status_code == 400
