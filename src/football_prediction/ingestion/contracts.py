from datetime import datetime
from enum import StrEnum
from typing import Self
from uuid import UUID

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)


class AvailabilityBasis(StrEnum):
    COLLECTED = "collected"
    SOURCE_TIMESTAMP = "source_timestamp"
    EVENT_DERIVED = "event_derived"
    CONSERVATIVE = "conservative"


class RawSnapshotContract(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
    )

    ingestion_run_id: UUID

    source: str = Field(
        min_length=1,
        max_length=80,
    )

    dataset: str = Field(
        min_length=1,
        max_length=100,
    )

    source_uri: str = Field(
        min_length=1,
    )

    object_key: str = Field(
        min_length=1,
        max_length=600,
    )

    content_sha256: str = Field(
        pattern=r"^[0-9a-f]{64}$",
    )

    media_type: str = Field(
        min_length=1,
        max_length=120,
    )

    http_status: int | None = Field(
        default=None,
        ge=100,
        le=599,
    )

    requested_at: datetime
    collected_at: datetime

    source_published_at: datetime | None = None

    available_at: datetime

    availability_basis: AvailabilityBasis

    schema_version: str = Field(
        default="1",
        min_length=1,
        max_length=30,
    )

    byte_size: int = Field(
        ge=0,
    )

    @field_validator(
        "requested_at",
        "collected_at",
        "source_published_at",
        "available_at",
    )
    @classmethod
    def require_timezone(
        cls,
        value: datetime | None,
    ) -> datetime | None:
        if value is None:
            return value

        if value.tzinfo is None or value.utcoffset() is None:
            raise ValueError("datetime values must be timezone-aware")

        return value

    @model_validator(mode="after")
    def validate_temporal_order(self) -> Self:
        if self.requested_at > self.collected_at:
            raise ValueError("requested_at cannot be after collected_at")

        if (
            self.source_published_at is not None
            and self.source_published_at > self.collected_at
        ):
            raise ValueError("source_published_at cannot be after collected_at")

        if self.available_at > self.collected_at:
            raise ValueError("available_at cannot be after collected_at")

        return self
