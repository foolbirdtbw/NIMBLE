import pytest
from utils.wget_parser import hashgen, RELATION_TYPES, _parse_timestamp, _write_edge
import os


class TestHashgen:
    def test_deterministic(self):
        h1 = hashgen(["a", "b", "c"])
        h2 = hashgen(["a", "b", "c"])
        assert h1 == h2

    def test_different_inputs(self):
        h1 = hashgen(["a"])
        h2 = hashgen(["b"])
        assert h1 != h2

    def test_returns_int(self):
        result = hashgen(["test"])
        assert isinstance(result, int)


class TestRelationTypes:
    def test_has_five_relations(self):
        assert len(RELATION_TYPES) == 5

    def test_expected_names(self):
        names = [r[0] for r in RELATION_TYPES]
        assert "used" in names
        assert "wasGeneratedBy" in names
        assert "wasInformedBy" in names
        assert "wasDerivedFrom" in names
        assert "wasAssociatedWith" in names

    def test_each_has_src_and_dst(self):
        for name, src, dst in RELATION_TYPES:
            assert isinstance(src, str) and src.startswith("prov:")
            assert isinstance(dst, str) and dst.startswith("prov:")
