"""Check pre-NMS coordinates without training or downloading weights."""

import pytest

from scripts.evaluate_yolo import average_predictions


def test_six_views_restore_coordinates_and_average_scores(monkeypatch):
    torch = pytest.importorskip("torch")
    ultralytics = pytest.importorskip("ultralytics")

    class Detector(torch.nn.Module):
        stride = torch.tensor([8, 16, 32])

        def __init__(self, score):
            super().__init__()
            self.score = torch.nn.Parameter(torch.tensor(score))

        def fuse(self, verbose):
            return self

        def forward(self, x, augment=False):
            w = x.shape[-1]
            boxes = x.new_tensor([w / 4, w / 2, w / 8, w / 4, self.score.item()])
            return boxes.view(1, 5, 1).expand(x.shape[0], -1, -1), None

    class Model:
        names = {0: "car"}

        def __init__(self, score, task="detect"):
            self.model = Detector(float(score))

    monkeypatch.setattr(ultralytics, "YOLO", Model)
    model = Model(0.2)
    average_predictions(model, [0.6], six_views=True)
    boxes = model.model(torch.zeros(2, 3, 384, 384))[0]
    expected = torch.tensor([[96, 288], [192, 192], [48, 48], [96, 96], [0.4, 0.4]])
    torch.testing.assert_close(boxes, expected.repeat(2, 1, 3))
