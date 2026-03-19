"""Product entity — static product characteristics."""

from dataclasses import dataclass, field
from .types import ProductID


@dataclass
class Product:
    """
    Static properties of a product model (SKU family, not individual size/colour).

    Assumptions (Phase 1):
    - A "product" here is a model/style, not a variant.
    - Weight is fixed per model (average across sizes).
    - Price and cost are fixed (no markdown logic yet — markdown is a flag).
    - is_new_product = True for the 5 products introduced mid-season.
    - Feature vector is used by the analog scorer (Module A).
    """

    product_id: ProductID
    name: str
    weight_kg: float             # average weight per unit
    price: float                 # selling price (EUR)
    cost: float                  # purchase cost (EUR)
    is_new_product: bool = False # True for mid-season introductions
    # Feature vector for analog similarity (Module A)
    # e.g. encoded category, style, price tier, fabric type, etc.
    features: list[float] = field(default_factory=list)
    # Optional metadata dict for extensibility
    metadata: dict = field(default_factory=dict)

    # ── derived properties ────────────────────────────────────────────────────

    @property
    def margin(self) -> float:
        """Gross margin per unit."""
        return self.price - self.cost

    def __repr__(self) -> str:
        tag = " [NEW]" if self.is_new_product else ""
        return (
            f"Product(id={self.product_id}, name={self.name}, "
            f"weight={self.weight_kg:.2f}kg, price={self.price:.0f}€{tag})"
        )
