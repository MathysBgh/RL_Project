"""Shared type aliases used across the project."""

from typing import NewType

# Semantic type aliases for clarity in function signatures
StoreID = NewType("StoreID", int)
ProductID = NewType("ProductID", int)
Week = NewType("Week", int)
