import pytest
from utils.trace_parser import TraceParser, METADATA


class TestTraceParser:
    def test_parser_isolation(self):
        p1 = TraceParser()
        p2 = TraceParser()
        assert p1.node_type_dict is not p2.node_type_dict

    def test_new_parser_starts_empty(self):
        p = TraceParser()
        assert len(p.node_type_dict) == 0
        assert len(p.edge_type_dict) == 0
        assert p.node_type_cnt == 0
        assert p.edge_type_cnt == 0

    def test_ensure_node_type_increments(self):
        p = TraceParser()
        p._ensure_node_type("Process")
        assert p.node_type_cnt == 1
        assert p.node_type_dict["Process"] == 0

    def test_ensure_node_type_idempotent(self):
        p = TraceParser()
        id1 = p._ensure_node_type("Process")
        id2 = p._ensure_node_type("Process")
        assert id1 == id2
        assert p.node_type_cnt == 1

    def test_ensure_edge_type_increments(self):
        p = TraceParser()
        p._ensure_edge_type("READ")
        assert p.edge_type_cnt == 1
        assert p.edge_type_dict["READ"] == 0


class TestMetadata:
    def test_expected_datasets(self):
        assert "trace" in METADATA
        assert "theia" in METADATA
        assert "cadets" in METADATA

    def test_has_train_and_test(self):
        for name in METADATA:
            assert "train" in METADATA[name]
            assert "test" in METADATA[name]
