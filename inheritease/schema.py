"""Pydantic data models for InheritEase.

`WillData` is the single source of truth for everything collected during the
interview. Each interview stage also has a small "extraction" model describing
exactly what the LLM is allowed to return for that stage, so every LLM answer
is schema-validated before it can touch the will data.
"""
from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

FamilyType = Literal["nuclear", "huf", "single_parent"]
AssetCategory = Literal[
    "immovable_property", "bank_account", "investment", "jewellery", "vehicle", "business", "other"
]
Ownership = Literal["self_acquired", "huf_share"]

# Persons to whom the Hindu Succession Act 1956 applies (section 2).
SUPPORTED_RELIGIONS = ("hindu", "buddhist", "jain", "sikh")

FAMILY_TYPE_LABELS = {
    "nuclear": "Nuclear family",
    "huf": "Hindu Undivided Family (HUF)",
    "single_parent": "Single-parent family",
}
ASSET_CATEGORY_LABELS = {
    "immovable_property": "Immovable property",
    "bank_account": "Bank account",
    "investment": "Investment",
    "jewellery": "Jewellery",
    "vehicle": "Vehicle",
    "business": "Business interest",
    "other": "Other",
}


def _clean(value):
    if isinstance(value, str):
        value = " ".join(value.split())
        return value or None
    return value


class _Base(BaseModel):
    model_config = {"extra": "ignore"}


class FamilyMember(_Base):
    name: str
    relationship: str = Field(description="e.g. spouse, son, daughter, mother, coparcener")
    age: Optional[int] = Field(default=None, ge=0, le=120)

    _n = field_validator("name", "relationship", mode="before")(_clean)


class Asset(_Base):
    category: AssetCategory = "other"
    description: str = Field(description="Plain description, e.g. '2BHK flat in Kothrud, Pune'")
    identifier: Optional[str] = Field(default=None, description="Account, folio, survey or registration number")
    estimated_value: Optional[float] = Field(default=None, ge=0, description="Approximate value in INR")
    ownership: Ownership = "self_acquired"
    specific_beneficiary: Optional[str] = Field(
        default=None, description="Name of the one person who receives this whole asset, if any"
    )

    _d = field_validator("description", "identifier", "specific_beneficiary", mode="before")(_clean)


class Beneficiary(_Base):
    name: str
    relationship: str
    age: Optional[int] = Field(default=None, ge=0, le=120)
    share_percent: Optional[float] = Field(
        default=None, ge=0, le=100, description="Share of the general estate, in percent"
    )

    _n = field_validator("name", "relationship", mode="before")(_clean)

    @property
    def is_minor(self) -> bool:
        return self.age is not None and self.age < 18


class Witness(_Base):
    name: str
    address: Optional[str] = None

    _n = field_validator("name", "address", mode="before")(_clean)


class WillData(_Base):
    # Stage 1 - personal details
    testator_name: Optional[str] = None
    testator_age: Optional[int] = Field(default=None, ge=0, le=120)
    testator_address: Optional[str] = None
    religion: Optional[str] = None
    # Stage 2 - family
    family_type: Optional[FamilyType] = None
    family_members: List[FamilyMember] = Field(default_factory=list)
    is_karta: Optional[bool] = None
    huf_name: Optional[str] = None
    family_done: bool = False
    # Stage 3 - assets
    assets: List[Asset] = Field(default_factory=list)
    assets_done: bool = False
    # Stage 4 - beneficiaries
    beneficiaries: List[Beneficiary] = Field(default_factory=list)
    # Stage 5 - executor
    executor_name: Optional[str] = None
    executor_relationship: Optional[str] = None
    alternate_executor_name: Optional[str] = None
    # Stage 6 - witnesses
    witnesses: List[Witness] = Field(default_factory=list)
    # Stage 7 - special wishes
    minor_guardian: Optional[str] = None
    residuary_beneficiary: Optional[str] = None
    special_wishes: Optional[str] = None
    wishes_done: bool = False

    _s = field_validator(
        "testator_name", "testator_address", "religion", "huf_name", "executor_name",
        "executor_relationship", "alternate_executor_name", "minor_guardian",
        "residuary_beneficiary", "special_wishes", mode="before",
    )(_clean)

    @property
    def minor_beneficiaries(self) -> List[Beneficiary]:
        return [b for b in self.beneficiaries if b.is_minor]

    @property
    def general_assets(self) -> List[Asset]:
        return [a for a in self.assets if not a.specific_beneficiary]

    @property
    def specific_assets(self) -> List[Asset]:
        return [a for a in self.assets if a.specific_beneficiary]


# --------------------------------------------------------------------------
# Per-stage extraction schemas (what the LLM may return for each stage)
# --------------------------------------------------------------------------

class PersonalExtract(_Base):
    testator_name: Optional[str] = None
    testator_age: Optional[int] = Field(default=None, ge=0, le=120)
    testator_address: Optional[str] = None
    religion: Optional[str] = None


class FamilyTypeExtract(_Base):
    family_type: Optional[FamilyType] = None


class FamilyExtract(_Base):
    family_members: Optional[List[FamilyMember]] = Field(
        default=None, description="The COMPLETE updated list of family members"
    )
    is_karta: Optional[bool] = None
    huf_name: Optional[str] = None
    no_family_members: bool = Field(default=False, description="True if the user says they have no spouse or children")


class AssetsExtract(_Base):
    assets: Optional[List[Asset]] = Field(default=None, description="The COMPLETE updated list of assets")
    no_more_assets: bool = False


class BeneficiariesExtract(_Base):
    beneficiaries: Optional[List[Beneficiary]] = Field(
        default=None, description="The COMPLETE updated list of beneficiaries"
    )
    assets: Optional[List[Asset]] = Field(
        default=None,
        description="Only if the user gives a whole asset to one person: the COMPLETE asset list "
        "with specific_beneficiary updated",
    )


class ExecutorExtract(_Base):
    executor_name: Optional[str] = None
    executor_relationship: Optional[str] = None
    alternate_executor_name: Optional[str] = None


class WitnessesExtract(_Base):
    witnesses: Optional[List[Witness]] = Field(default=None, description="The COMPLETE updated list of witnesses")


class WishesExtract(_Base):
    minor_guardian: Optional[str] = None
    residuary_beneficiary: Optional[str] = None
    special_wishes: Optional[str] = None
    nothing_more: bool = False


# --------------------------------------------------------------------------
# Clause drafting schema (LLM output of the clause extraction workflow)
# --------------------------------------------------------------------------

class DraftClause(_Base):
    clause_id: str = Field(description="ID of the library clause this text is based on, e.g. 'CL-EXECUTOR'")
    heading: str
    text: str = Field(min_length=20)
    legal_basis: List[str] = Field(
        default_factory=list, description="IDs of the retrieved statute sections relied on, e.g. 'ISA-63'"
    )


class ClauseSet(_Base):
    clauses: List[DraftClause] = Field(min_length=1)
