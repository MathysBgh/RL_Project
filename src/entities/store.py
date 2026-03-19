"""Store entity — static store characteristics."""

from dataclasses import dataclass, field
from .types import StoreID


@dataclass
class Store:
    """
    Static properties of a retail store.

    Assumptions (Phase 1):
    - Weight capacity is the only binding physical constraint.
    - Width limit (max active models) is derived from store area linearly.
    - All stores share the same price / cost structure (see config).
    """

    store_id: StoreID
    area_m2: float                   # floor area in square metres
    capacity_kg: float               # maximum stock weight in kg
    max_models: int                  # maximum number of distinct product models
    # Optional metadata for Module A scoring
    metadata: dict = field(default_factory=dict)

    # ── derived properties ────────────────────────────────────────────────────

    @property
    def display_name(self) -> str:
        return f"Store-{self.store_id}"

    def __repr__(self) -> str:
        return (
            f"Store(id={self.store_id}, area={self.area_m2:.0f}m², "
            f"cap={self.capacity_kg:.0f}kg, max_models={self.max_models})"
        )
