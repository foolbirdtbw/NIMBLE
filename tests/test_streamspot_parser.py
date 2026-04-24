import pytest
from utils.loaddata import StreamspotDataset, WgetDataset


class TestDatasetClassesExist:
    def test_streamspot_class_imports(self):
        assert StreamspotDataset is not None

    def test_wget_class_imports(self):
        assert WgetDataset is not None

    def test_streamspot_is_dgl_dataset(self):
        import dgl
        assert issubclass(StreamspotDataset, dgl.data.DGLDataset)

    def test_wget_is_dgl_dataset(self):
        import dgl
        assert issubclass(WgetDataset, dgl.data.DGLDataset)
