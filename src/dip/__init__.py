"""DIP SDK v0.1 -- Deterministic Interface Protocol (internal dogfood).

INTERNAL USE ONLY -- NOT FOR PUBLIC DISTRIBUTION.

The DIP SDK provides tools for:
- Validating DIP-grade receipts against the schema
- Validating and auditing route cards
- Running certification against evidence directories
- CLI commands for scoring, auditing, and certifying models
"""

__version__ = "0.1.0-internal"

from .schema import (
    DIPReceipt,
    REQUIRED_FIELDS,
    OPTIONAL_FIELDS,
    validate_receipt,
)
from .route_card import (
    RouteCard,
    VALID_GATES,
    validate_route_card,
)
from .auditor import (
    AuditResult,
    audit_route_card,
    certify_route_card,
)

__all__ = [
    "__version__",
    "DIPReceipt",
    "REQUIRED_FIELDS",
    "OPTIONAL_FIELDS",
    "validate_receipt",
    "RouteCard",
    "VALID_GATES",
    "validate_route_card",
    "AuditResult",
    "audit_route_card",
    "certify_route_card",
]
