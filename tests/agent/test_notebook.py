import pytest
from nightrun.agent.notebook import LabNotebook, NotebookEntry, WelfordState


class TestWelford:
    def test_single_value(self):
        w = WelfordState()
        w.update(5.0)
        assert w.mean == 5.0
        assert w.count == 1
        assert w.variance == 0.0

    def test_known_sequence(self):
        w = WelfordState()
        for v in [2, 4, 4, 4, 5, 5, 7, 9]:
            w.update(v)
        assert w.count == 8
        assert abs(w.mean - 5.0) < 1e-10
        assert abs(w.variance - 4.0) < 1e-10

    def test_std(self):
        w = WelfordState()
        for v in [10, 10, 10]:
            w.update(v)
        assert w.std == 0.0


class TestLabNotebook:
    def test_record_and_retrieve(self):
        nb = LabNotebook()
        entry = NotebookEntry(node_id="n1", hypothesis="test lr=1e-4", config_patch={"lr": 1e-4}, metric_name="accuracy", metric_value=0.85)
        nb.record(entry)
        assert len(nb.entries) == 1
        stats = nb.get_stats("accuracy")
        assert stats.mean == 0.85

    def test_best_tracking(self):
        nb = LabNotebook()
        for i, val in enumerate([0.7, 0.9, 0.8]):
            nb.record(NotebookEntry(node_id=f"n{i}", hypothesis=f"test {i}", config_patch={}, metric_name="f1", metric_value=val))
        best_val, best_id = nb.get_best("f1")
        assert best_val == 0.9
        assert best_id == "n1"

    def test_lineage(self):
        nb = LabNotebook()
        nb.record(NotebookEntry(node_id="root", hypothesis="baseline", config_patch={}, metric_name="acc", metric_value=0.5))
        nb.record(NotebookEntry(node_id="child", hypothesis="lr change", config_patch={}, metric_name="acc", metric_value=0.6, parent_id="root", depth=1))
        nb.record(NotebookEntry(node_id="grandchild", hypothesis="wd change", config_patch={}, metric_name="acc", metric_value=0.7, parent_id="child", depth=2))
        lineage = nb.get_lineage("grandchild")
        assert len(lineage) == 3
        assert lineage[0].node_id == "root"

    def test_summary(self):
        nb = LabNotebook()
        nb.record(NotebookEntry(node_id="n1", hypothesis="test", config_patch={}, metric_name="loss", metric_value=2.0))
        nb.record(NotebookEntry(node_id="n2", hypothesis="test2", config_patch={}, metric_name="loss", metric_value=1.5))
        s = nb.summary()
        assert s["total_experiments"] == 2
        assert "loss" in s["metrics_tracked"]

    def test_to_json(self):
        nb = LabNotebook()
        nb.record(NotebookEntry(node_id="n1", hypothesis="test", config_patch={"lr": 0.01}, metric_name="acc", metric_value=0.9))
        j = nb.to_json()
        assert "n1" in j
        assert "0.01" in j
