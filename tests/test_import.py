"""Smoke test: the benchmark package is importable."""


def test_import_benchmark():
    import benchmark

    assert benchmark.__doc__
