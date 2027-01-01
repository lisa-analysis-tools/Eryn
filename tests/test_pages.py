"""The programs of the pages "Ensemble" and "Moves" run, and the first one goes on from its file."""

import os
import re
import tempfile
import textwrap
import unittest
from pathlib import Path

PAGES = Path(__file__).parents[1] / "docs" / "source" / "user"


def blocks(page):
    found = re.findall(
        r"^( *)\.\. code-block:: python\n\n((?:\1 +.*\n|\n)+)", (PAGES / page).read_text(), re.M
    )
    return [textwrap.dedent(code) for _, code in found]


class PagesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(folder.name)

    def test_stop_and_go_on_and_has_it_converged(self):
        program, autocorrelation = blocks("ensemble.rst")
        names = {}
        exec(program, names)
        self.assertEqual(names["sampler"].iteration, 1000)
        exec(program, names)
        self.assertEqual(names["sampler"].iteration, 2000)
        exec(autocorrelation, names)
        # the window of the page is wide enough for its own example
        self.assertLess(names["tau"], 100 / 5)
        self.assertGreater(names["tau"], 1)

    def test_an_unknown_number_of_pulses(self):
        (program,) = blocks("moves.rst")
        names = {}
        exec(program, names)
        self.assertEqual(names["number"].shape, (2000, 32))


if __name__ == "__main__":
    unittest.main()
