# -*- coding: utf-8 -*-
# Configuration file for the Sphinx documentation builder.
#
# This file only contains a selection of the most common options. For a full
# list see the documentation:
# https://www.sphinx-doc.org/en/master/usage/configuration.html
# -- Path setup --------------------------------------------------------------
# If extensions (or modules to document with autodoc) are in another directory,
# add these directories to sys.path here. If the directory is relative to the
# documentation root, use os.path.abspath to make it absolute, like shown here.
#
import importlib.metadata
import os
import sys

project = "Eryn"
copyright = "2021, Michael Katz and Nikos Karnesis"
author = "Michael Katz and Nikos Karnesis"

# The full version, including alpha/beta/rc tags
release = importlib.metadata.version("eryn")

dir_path = os.path.dirname(os.path.realpath(__file__)) + "/../../"

import re

# The only copy of the tutorials in the repository is the one in examples/. Here their links to the
# published pages become links to the pages that are built now, which may have more in them. nbsphinx
# cannot show code in the text of a link, so the code marks are taken out there.
PAGES = r"https://lisa-analysis-tools\.github\.io/Eryn/"
for name in ("Eryn_tutorial.ipynb", "Group_stretch_tutorial.ipynb"):
    with open(dir_path + "examples/" + name, encoding="utf-8") as f:
        text = f.read()
    text = re.sub(PAGES + r"(\w+_tutorial)\.html", r"\1.ipynb", text)
    text = re.sub(PAGES + r"(user/\w+)\.html", r"\1.rst", text)
    text = re.sub(r"\[`([^`\]]+)`\]\(", r"[\1](", text)
    with open(dir_path + "docs/source/" + name, "w", encoding="utf-8") as f:
        f.write(text)

sys.path.insert(0, os.path.abspath("../../"))

here = os.path.abspath(os.path.dirname(__file__))


# -- General configuration ---------------------------------------------------
# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
html_theme = "sphinx_rtd_theme"
extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.doctest",
    "sphinx.ext.intersphinx",
    "sphinx.ext.napoleon",
    "sphinx.ext.autosummary",
    "sphinx_rtd_theme",
    "sphinx_tippy",
    "nbsphinx",
    "sphinx.ext.mathjax",
    "IPython.sphinxext.ipython_console_highlighting",
]

source_suffix = [".rst"]

# Add any paths that contain templates here, relative to this directory.
templates_path = ["_templates"]

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

import sphinx_rtd_theme

autodoc_member_order = "bysource"


def skip(app, what, name, obj, would_skip, options):
    if name == "__call__":
        return False
    return would_skip


def setup(app):
    app.connect("autodoc-skip-member", skip)


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ["_static"]
html_css_files = ["tables.css"]

html_theme_options = {
    "display_version": True,
    "prev_next_buttons_location": "both",
    "style_nav_header_background": "coral",
    # Toc options
    "collapse_navigation": True,
    "sticky_navigation": True,
    "navigation_depth": 4,
}

