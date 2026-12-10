"""Shared test setup.

The private repo's conftest also mints a throwaway signing key for the pack
signing tests. Signing isn't part of this showcase, so all that's left is
putting tools/ on the import path.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
