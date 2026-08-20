from __future__ import annotations

from pathlib import Path
import sys
from setuptools import find_packages, setup

sys.path.insert(0, str(Path(__file__).parent))
from local_notebooklm.version import __version__

setup(
    name="local-notebooklm",
    version=__version__,
    description="A Local Agentic Document RAG system running entirely offline with Qwen LLM.",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="Gökdeniz Gülmez",
    author_email="goekdenizguelmez@gmail.com",
    url="https://github.com/Goekdeniz-Guelmez/Local-NotebookLM",
    license="Apache-2.0",
    packages=find_packages(),
    python_requires=">=3.10",
    classifiers=[
        "Programming Language :: Python :: 3.12",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
    ],
    include_package_data=True,
)