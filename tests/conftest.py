from pathlib import Path

import pytest
import torch

from toposid.data import Catalog, read, split, training_sessions


@pytest.fixture(autouse=True)
def seed():
    torch.set_num_threads(1)
    torch.manual_seed(42)


@pytest.fixture
def examples():
    return Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def catalog(examples):
    return Catalog(read(examples / "catalog.jsonl"))


@pytest.fixture
def sessions(examples, catalog):
    return training_sessions(split(read(examples / "sessions.jsonl"))[0], catalog.index)
