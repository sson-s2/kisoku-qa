import pytest

from kisoku_qa.ingest import load_chunks


@pytest.fixture(scope="session")
def chunks():
    return load_chunks()
