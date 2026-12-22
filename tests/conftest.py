import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from chainbot import core  # noqa: E402
from chainbot.rules import W, H  # noqa: E402


def board_from(rows):
    """Build a board from text rows, top row first. '.' empty, digits 1-5 colours, 'G' garbage."""
    b = core.new_board()
    for i, line in enumerate(reversed(rows)):
        for x, ch in enumerate(line):
            b[x, i] = 0 if ch == "." else (6 if ch == "G" else int(ch))
    return b


def random_board(rng, fill=0.5, colors=4, garbage=0.1):
    b = core.new_board()
    for x in range(W):
        h = int(rng.integers(0, int(H * fill) + 1))
        for y in range(h):
            b[x, y] = 6 if rng.random() < garbage else int(rng.integers(1, colors + 1))
    return b


@pytest.fixture(scope="session")
def qapp():
    """The one Qt application of the test run. It must be a QApplication: Qt aborts the whole process when a
    widget is made while only a QGuiApplication exists, and a process can only ever have one of them."""
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    widgets = pytest.importorskip("PySide6.QtWidgets")
    return widgets.QApplication.instance() or widgets.QApplication([])


@pytest.fixture
def rng():
    return np.random.default_rng(12345)


@pytest.fixture
def scratch():
    return dict(mark=np.zeros((W, H), np.int8), fall=np.zeros((W, H), np.int8), info=np.zeros(4, np.int32),
                hs=np.zeros(W, np.int32))


@pytest.fixture
def one_torch_thread():
    """Tiny networks on the CPU run several times faster without a thread pool (and the tests run in parallel)."""
    torch = pytest.importorskip("torch")
    n = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(n)
