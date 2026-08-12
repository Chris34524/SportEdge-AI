from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    DateTime,
    Index,
    String,
    UniqueConstraint,
    Uuid,
)
from sqlalchemy.orm import Mapped, mapped_column

from football_prediction.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class ExternalEntityId(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    __tablename__ = "external_entity_ids"

    __table_args__ = (
        UniqueConstraint(
            "entity_type",
            "source",
            "external_id",
            name="uq_external_entity_source_id",
        ),
        Index(
            "ix_external_entity_internal",
            "entity_type",
            "internal_id",
        ),
    )

    entity_type: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    internal_id: Mapped[UUID] = mapped_column(
        Uuid(as_uuid=True),
        nullable=False,
    )

    source: Mapped[str] = mapped_column(
        String(80),
        nullable=False,
    )

    external_id: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    valid_from: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    valid_to: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )
