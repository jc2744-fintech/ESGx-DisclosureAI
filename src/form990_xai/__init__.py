"""TaxGuard-XAI: audit-first, explainable review prioritization for IRS Form 990 filings.

Scores produced by this package rank records for *human verification*. They are never
findings of fraud, noncompliance, intent, or legal liability.
"""

from __future__ import annotations

__version__ = "1.0.0"

#: Version stamp written into every normalized row produced by the parsers.
PARSER_VERSION = f"form990-xai-parser-{__version__}"

#: Caveat attached to every score and explanation emitted by the package.
INTERPRETATION = "screening priority only; not a compliance finding"

__all__ = ["INTERPRETATION", "PARSER_VERSION", "__version__"]
