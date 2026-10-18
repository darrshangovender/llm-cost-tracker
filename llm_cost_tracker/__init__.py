"""llm-cost-tracker: token, cost and latency records for LLM calls, tagged by your own context."""

from .pricing import (
    ACTIVE,
    BUILTIN,
    PRICES,
    Price,
    PriceTable,
    estimate_cost,
    load_price_table,
    price_for,
    reset_table,
    set_price,
    use_table,
)
from .report import by_model, by_tag, matrix, reprice, total
from .store import Call, Store, default_store
from .wrapper import tagged, track, untrack

__version__ = "0.1.0"
__all__ = [
    "ACTIVE",
    "BUILTIN",
    "PRICES",
    "Call",
    "Price",
    "PriceTable",
    "Store",
    "by_model",
    "by_tag",
    "default_store",
    "estimate_cost",
    "load_price_table",
    "matrix",
    "price_for",
    "reprice",
    "reset_table",
    "set_price",
    "tagged",
    "total",
    "track",
    "untrack",
    "use_table",
]
