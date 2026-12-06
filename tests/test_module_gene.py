"""Gene analysis utility tests.

Scope
-----
Tests `ggml_ot.gene.ranking._ranking` input validation behavior.

"""

import numpy as np
import pytest
import importlib

from anndata import AnnData

import pandas as pd

import ggml_ot

ranking_mod = importlib.import_module("ggml_ot.gene.ranking")
_ranking = ranking_mod._ranking
enrichment_mod = importlib.import_module("ggml_ot.gene._enrichment")


def _signed_loading_adata():
    adata = AnnData(X=np.zeros((3, 5), dtype=np.float32))
    adata.var_names = ["pos_1", "neg_1", "pos_2", "neg_2", "mid"]
    adata.varm["W_ggml"] = np.array([[4.0], [-3.0], [2.0], [-5.0], [1.0]], dtype=np.float32)
    return adata


@pytest.mark.anndata
def test_ranking_validates_component_indices():
    """Invalid component indices should raise a ValueError."""
    adata = AnnData(X=np.zeros((3, 4), dtype=np.float32))
    adata.varm["W_ggml"] = np.ones((4, 2), dtype=np.float32)

    with pytest.raises(ValueError, match=r"greater than zero"):
        _ranking(adata, components="0")


@pytest.mark.anndata
def test_ranking_validates_n_genes():
    """Requesting too many genes should raise a ValueError."""
    adata = AnnData(X=np.zeros((3, 4), dtype=np.float32))
    adata.varm["W_ggml"] = np.ones((4, 2), dtype=np.float32)

    with pytest.raises(ValueError, match=r"Tried to plot"):
        _ranking(adata, components="1", n_genes=999)


@pytest.mark.anndata
def test_ranking_validates_polarity():
    """Invalid polarity names should raise a ValueError."""
    adata = AnnData(X=np.zeros((3, 4), dtype=np.float32))
    adata.varm["W_ggml"] = np.ones((4, 2), dtype=np.float32)

    with pytest.raises(ValueError, match=r"polarity"):
        _ranking(adata, components="1", polarity="minimum")


@pytest.mark.anndata
def test_ranking_returns_shown_genes(monkeypatch):
    """Returned genes should match the ranking plot order."""
    adata = AnnData(X=np.zeros((3, 5), dtype=np.float32))
    adata.var_names = ["pos_1", "neg_1", "pos_2", "neg_2", "mid"]
    adata.varm["W_ggml"] = np.array([[4.0], [-3.0], [2.0], [-5.0], [1.0]], dtype=np.float32)

    monkeypatch.setattr(ranking_mod, "ranking", lambda *args, **kwargs: None)
    monkeypatch.setattr(ranking_mod, "savefig_or_show", lambda *args, **kwargs: None)

    top_genes = _ranking(adata, components="1", polarity="both", n_genes=4, show=False)

    np.testing.assert_array_equal(top_genes, [["pos_1", "pos_2", "neg_1", "neg_2"]])


@pytest.mark.anndata
@pytest.mark.parametrize(
    ("up_regulated", "down_regulated", "expected"),
    [
        (False, False, ["neg_2", "pos_1", "neg_1"]),
        (True, False, ["pos_1", "pos_2", "mid"]),
        (False, True, ["neg_2", "neg_1", "mid"]),
    ],
)
def test_top_ranked_lists_strongest_gene_first(up_regulated, down_regulated, expected):
    """Top-ranked genes start with the largest contribution, as ordered enrichment queries require."""
    top_genes = ggml_ot.gene.top_ranked(
        _signed_loading_adata(), n_genes=3, up_regulated=up_regulated, down_regulated=down_regulated
    )

    np.testing.assert_array_equal(top_genes, [expected])


@pytest.mark.anndata
def test_enrichment_sends_ordered_query_and_sources_to_gprofiler(monkeypatch):
    """The g:Profiler query lists the strongest gene first and only tests the requested sources."""
    calls = []

    class FakeGProfiler:
        def __init__(self, **kwargs):
            pass

        def profile(self, **kwargs):
            calls.append(kwargs)
            return pd.DataFrame({"name": ["term"], "p_value": [1e-3]})

    monkeypatch.setattr(enrichment_mod.gprofiler, "GProfiler", FakeGProfiler)
    monkeypatch.setattr(enrichment_mod, "savefig_or_show", lambda *args, **kwargs: None)

    ggml_ot.gene.enrichment(
        _signed_loading_adata(), n_genes=3, ordered=True, sources=["GO:BP", "REAC", "WP"], show=False
    )

    assert calls[0]["query"] == ["neg_2", "pos_1", "neg_1"]
    assert calls[0]["ordered"] is True
    assert calls[0]["sources"] == ["GO:BP", "REAC", "WP"]
