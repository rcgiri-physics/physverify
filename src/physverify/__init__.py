"""physverify: code verification for numerical simulation."""

from .checks import Check, OrderResult, Result, SkipCheck, requires
from .mms import ManufacturedODE, mms_order_study, zero_source
from .order import (
    brownian_paths,
    check_exact,
    check_order,
    check_order_mc,
    check_time_grid,
    fit_order,
    pairwise_orders,
)
from .studies import invariant_study, ode_checks, patch_study, reference_study

__version__ = "0.11.0"

__all__ = [
    "Check",
    "ManufacturedODE",
    "OrderResult",
    "Result",
    "SkipCheck",
    "brownian_paths",
    "check_exact",
    "check_order",
    "check_order_mc",
    "check_time_grid",
    "fit_order",
    "invariant_study",
    "mms_order_study",
    "ode_checks",
    "pairwise_orders",
    "requires",
    "patch_study",
    "reference_study",
    "zero_source",
]
