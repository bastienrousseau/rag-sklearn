from ingest import clean, split_sections


def test_clean_turns_roles_into_text():
    text = "Uses :class:`~sklearn.svm.SVC` and :ref:`Imputation <impute>` [1]_."
    assert clean(text) == "Uses SVC and Imputation."


def test_clean_drops_figures_and_references_but_keeps_text():
    text = """Before.

.. figure:: img.png
   :align: center

Middle.

.. rubric:: References

.. [1] Some paper.
   Journal, 2020.
"""
    out = clean(text)
    assert "Before." in out and "Middle." in out
    assert "img.png" not in out and "Some paper" not in out


def test_split_sections_keeps_titles_and_bodies():
    text = """Intro.

=====
First
=====
Body one.

Second
------
Body two."""
    sections = [(title, body.strip()) for title, body in split_sections(text)]
    assert sections == [("", "Intro."), ("First", "Body one."), ("Second", "Body two.")]
