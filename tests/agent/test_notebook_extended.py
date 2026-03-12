"""Extended notebook tests for uncovered paths."""
import pytest
from nightrun.agent.notebook import LabNotebook, NotebookEntry, WelfordState


class TestWelfordExtended:
    def test_sample_variance_single(self):
        w = WelfordState()
        w.update(5.0)
        assert w.sample_variance == 0.0

    def test_sample_std(self):
        w = WelfordState()
        for v in [2, 4, 4, 4, 5, 5, 7, 9]:
            w.update(v)
        assert w.sample_std > 0
        assert w.sample_std > w.std  # sample > population for n>1

    def test_population_vs_sample(self):
        w = WelfordState()
        for v in [10, 20]:
            w.update(v)
        # Population variance = 25, sample variance = 50
        assert abs(w.variance - 25.0) < 1e-10
        assert abs(w.sample_variance - 50.0) < 1e-10


class TestLabNotebookExtended:
    def test_get_history_filtered(self):
        nb = LabNotebook()
        nb.record(NotebookEntry(node_id="n1", hypothesis="t1", config_patch={}, metric_name="acc", metric_value=0.8))
        nb.record(NotebookEntry(node_id="n2", hypothesis="t2", config_patch={}, metric_name="loss", metric_value=1.5))
        nb.record(NotebookEntry(node_id="n3", hypothesis="t3", config_patch={}, metric_name="acc", metric_value=0.9))

        acc_history = nb.get_history("acc")
        assert len(acc_history) == 2
        all_history = nb.get_history()
        assert len(all_history) == 3

    def test_get_stats_nonexistent(self):
        nb = LabNotebook()
        assert nb.get_stats("nonexistent") is None

    def test_get_best_nonexistent(self):
        nb = LabNotebook()
        assert nb.get_best("nonexistent") is None

    def test_record_none_metric(self):
        nb = LabNotebook()
        nb.record(NotebookEntry(node_id="n1", hypothesis="t1", config_patch={}, metric_name="acc", metric_value=None))
        assert nb.get_stats("acc") is None
        assert nb.get_best("acc") is None

    def test_lineage_nonexistent(self):
        nb = LabNotebook()
        nb.record(NotebookEntry(node_id="n1", hypothesis="t1", config_patch={}, metric_name="acc"))
        assert nb.get_lineage("nonexistent") == []
