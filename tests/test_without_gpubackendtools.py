"""Eryn works without gpubackendtools; only the deprecated ParaEnsembleSampler asks for it."""

import importlib
import subprocess
import sys
import unittest
from unittest import mock


class WithoutGPUBackendToolsTest(unittest.TestCase):
    def test_no_module_imports_it(self):
        """In a fresh interpreter in which gpubackendtools cannot be imported."""
        code = (
            "import sys; sys.modules['gpubackendtools'] = None\n"
            "import importlib, pkgutil, eryn\n"
            "for module in pkgutil.walk_packages(eryn.__path__, 'eryn.'):\n"
            "    importlib.import_module(module.name)\n"
        )
        done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], capture_output=True)
        self.assertEqual(done.returncode, 0, done.stderr.decode())

    def test_the_deprecated_sampler_names_the_extra(self):
        import eryn.paraensemble as original

        try:
            with mock.patch.dict(sys.modules, {"gpubackendtools": None}):
                sys.modules.pop("eryn.paraensemble")
                module = importlib.import_module("eryn.paraensemble")
                with self.assertRaisesRegex(ImportError, r"eryn\[gpu\]"):
                    module.ParaEnsembleSampler._resolve_compute_backend(None, None)
        finally:
            sys.modules["eryn"].paraensemble = original


if __name__ == "__main__":
    unittest.main()
