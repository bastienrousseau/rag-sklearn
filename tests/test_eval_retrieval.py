from eval_retrieval import first_hit_rank

RESULTS = [
    {"source": "svm.rst", "section": "Usage"},
    {"source": "tree.rst", "section": "Usage"},
    {"source": "tree.rst", "section": "Pruning"},
]


def test_rank_by_file():
    assert first_hit_rank(RESULTS, {"tree.rst"}) == 2


def test_rank_by_section():
    assert first_hit_rank(RESULTS, {"tree.rst#Pruning"}, sections=True) == 3


def test_first_of_several_sources_wins():
    assert first_hit_rank(RESULTS, {"tree.rst#Pruning", "svm.rst#Usage"}, sections=True) == 1


def test_not_found():
    assert first_hit_rank(RESULTS, {"svm.rst#Pruning"}, sections=True) is None
