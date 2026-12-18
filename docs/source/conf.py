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
# import os
from pathlib import Path
from sphinx.ext import autodoc
import sys

# Make hpdisplay importable
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))


# -- Project information -----------------------------------------------------

project = 'Haverah Park Display'
copyright = '2026, Quentin Luce'
author = 'Quentin Luce'

# The full version, including alpha/beta/rc tags (rc = release candidate)
release = '0.1.0'

primary_domain = "py"

# -- General configuration ---------------------------------------------------

# Add any Sphinx extension module names here, as strings. They can be
# extensions coming with Sphinx (named 'sphinx.ext.*') or your custom
# ones.
extensions = [
	"sphinx.ext.autodoc", # extract documentation from python source
	"sphinx.ext.napoleon", # convert NumPy-style docstrings into autodoc stuff
	"sphinx.ext.intersphinx",
]
autodoc_typehints = "description"
autodoc_typehints_format = "short"

# Add any paths that contain templates here, relative to this directory.
templates_path = ['_templates']

# List of patterns, relative to source directory, that match files and
# directories to ignore when looking for source files.
# This pattern also affects html_static_path and html_extra_path.
exclude_patterns = []

language = "en"

# Customise the member order used by autodoc's "groupwise" mode.
# from https://stackoverflow.com/questions/78730045/how-to-order-class-attributes-before-methods-with-autoclass-in-sphinx-docs
autodoc_use_legacy_class_based = True

# Original order
# autodoc.Documenter.member_order = 0
# autodoc.ExceptionDocumenter.member_order = 10
# autodoc.ClassDocumenter.member_order = 20
# autodoc.FunctionDocumenter.member_order = 30
# autodoc.DataDocumenter.member_order = 40
# autodoc.MethodDocumenter.member_order = 50
# autodoc.AttributeDocumenter.member_order = 60
# autodoc.PropertyDocumenter.member_order = 60

# New order
autodoc.Documenter.member_order = 0
autodoc.DataDocumenter.member_order = 10
autodoc.FunctionDocumenter.member_order = 20
autodoc.ClassDocumenter.member_order = 30
autodoc.AttributeDocumenter.member_order = 40
autodoc.PropertyDocumenter.member_order = 40
autodoc.MethodDocumenter.member_order = 50
autodoc.ExceptionDocumenter.member_order = 60


# -- Options for HTML output -------------------------------------------------

# The theme to use for HTML and HTML Help pages.  See the documentation for
# a list of builtin themes.
#
# html_theme = 'alabaster'
html_theme = "sphinx_rtd_theme"

# Add any paths that contain custom static files (such as style sheets) here,
# relative to this directory. They are copied after the builtin static files,
# so a file named "default.css" will overwrite the builtin "default.css".
html_static_path = ['_static']

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}
