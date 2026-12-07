import pytest

def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption('--real-bin-dir', action='store', default=None)

@pytest.fixture
def real_bin_dir(request: pytest.FixtureRequest) -> str:
    path = request.config.getoption('--real-bin-dir')
    if path is None:
        pytest.skip(
            'pass --real-bin-dir=<dataset_folder> to test against a real .bin file'
        )
    return path
