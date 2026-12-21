"""The schemas ARE the prompt.

The model sees each class name, field name, type and `description`, so write them
the way you'd brief a colleague. Types become hard constraints:
  * Literal / Enum  -> the model must pick one of the allowed values
  * Optional        -> "leave it empty if the text doesn't say" (stops made-up values)
  * nested models   -> structured sub-objects, lists of objects
  * validators      -> business rules checked in code after the model answers
"""

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, model_validator


class WorkMode(str, Enum):
    remote = "remote"
    hybrid = "hybrid"
    onsite = "onsite"


class SalaryRange(BaseModel):
    """A yearly salary range."""

    min_amount: int = Field(description="Lower bound per year, as a plain number (45 LPA -> 4500000)")
    max_amount: int = Field(description="Upper bound per year, as a plain number")
    currency: str = Field(default="INR", description="ISO currency code, e.g. INR, USD")


class JobPost(BaseModel):
    """One job advert, normalised."""

    company: str
    title: str = Field(description="Job title in Title Case, without emojis")
    seniority: Literal["junior", "mid", "senior", "staff"]
    work_mode: WorkMode
    location: Optional[str] = Field(default=None, description="City, or None if fully remote")
    skills: list[str] = Field(description="Required skills only; leave out 'nice to have' ones")
    min_years_experience: Optional[int] = Field(default=None, description="None if not stated")
    salary: Optional[SalaryRange] = Field(default=None, description="None if pay is not disclosed")


class JobPosts(BaseModel):
    """Every job advert found in the text."""

    posts: list[JobPost]


class LineItem(BaseModel):
    description: str
    quantity: int
    unit_price: float


class Invoice(BaseModel):
    """An invoice. Amounts are plain numbers without thousands separators."""

    invoice_number: str
    vendor: str
    customer: str
    line_items: list[LineItem]
    subtotal: float
    tax: float
    total: float

    @model_validator(mode="after")
    def amounts_add_up(self) -> "Invoice":
        """Never trust model arithmetic: check it in code."""
        items_sum = sum(i.quantity * i.unit_price for i in self.line_items)
        if abs(items_sum - self.subtotal) > 0.01:
            raise ValueError(f"line items sum to {items_sum}, but subtotal is {self.subtotal}")
        if abs(self.subtotal + self.tax - self.total) > 0.01:
            raise ValueError(f"subtotal + tax = {self.subtotal + self.tax}, but total is {self.total}")
        return self
