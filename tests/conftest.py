import sys
from pathlib import Path

import pytest

rootDir = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(rootDir))

from pf.data.treeCapture import LoadCaptures


@pytest.fixture(scope="session", name="formScreen")
def FormScreen():
    return LoadCaptures(rootDir / "data/captures/capture_2026-10-31.log", "cap", keepOffscreen=True)[-1]


@pytest.fixture(scope="session", name="tinyVocab")
def TinyVocab(tmp_path_factory):
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "task", ":", "update", "my",
             "shipping", "address", "|", "edit", "##text", "jordan", "avery", "text", "##view",
             "app", "screen", "phone", "number", "+", "1", "202", "-", "555", "01", "##48"]
    p = tmp_path_factory.mktemp("v") / "vocab.txt"
    p.write_text("\n".join(words) + "\n", encoding="utf-8")
    return str(p)
