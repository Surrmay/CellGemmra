"""Tests for gene symbol harmonization and shared gene universe."""

from vtb.data.genes import HgncMappings, compute_intersection_universe, normalize_gene_symbol


def test_normalize_gene_symbol_basic_and_ambiguous() -> None:
    assert normalize_gene_symbol("stat1") == "STAT1"
    assert normalize_gene_symbol(' "IFIT1 /// IFIT1" ') == "IFIT1"
    assert normalize_gene_symbol("IFIT1 /// IFIT2") is None
    assert normalize_gene_symbol("---") is None
    assert normalize_gene_symbol("12345") is None
    assert normalize_gene_symbol(None) is None


def test_normalize_gene_symbol_with_hgnc_aliases_and_ids() -> None:
    hgnc = HgncMappings(
        protein_coding_symbols=frozenset({"STAT1", "MX1", "IFNG"}),
        alias_to_symbol={"OLD_STAT1": "STAT1"},
        ensembl_to_symbol={"ENSG00000115415": "STAT1"},
        entrez_to_symbol={"6772": "STAT1"},
    )
    assert normalize_gene_symbol("OLD_STAT1", hgnc=hgnc) == "STAT1"
    assert normalize_gene_symbol("ENSG00000115415", hgnc=hgnc) == "STAT1"
    assert normalize_gene_symbol("6772", hgnc=hgnc) == "STAT1"
    assert normalize_gene_symbol("NONEXISTENT", hgnc=hgnc) is None


def test_compute_intersection_universe() -> None:
    u = compute_intersection_universe(
        [["MX1", "STAT1", "A"], ["STAT1", "B", "MX1"], ["STAT1", "MX1"]]
    )
    assert u == ["MX1", "STAT1"]
    assert compute_intersection_universe([]) == []
