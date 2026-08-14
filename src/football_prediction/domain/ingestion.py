from datetime import datetime
from uuid import UUID

from sqlalchemy import (
    BigInteger,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from football_prediction.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class IngestionRun(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    __tablename__ = "ingestion_runs"

    source: Mapped[str] = mapped_column(
        String(80),
        nullable=False,
        index=True,
    )

    dataset: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
        index=True,
    )

    mode: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
    )

    status: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="started",
    )

    started_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    finished_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    records_received: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    records_written: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    records_rejected: Mapped[int] = mapped_column(
        Integer,
        nullable=False,
        default=0,
    )

    error_message: Mapped[str | None] = mapped_column(
        Text,
        nullable=True,
    )

    snapshots: Mapped[list["SourceSnapshot"]] = relationship(
        back_populates="ingestion_run",
        cascade="all, delete-orphan",
    )


class SourceSnapshot(
    UUIDPrimaryKeyMixin,
    Base,
):
    __tablename__ = "source_snapshots"

    __table_args__ = (
        UniqueConstraint(
            "object_key",
            name="uq_source_snapshots_object_key",
        ),
        Index(
            "ix_source_snapshots_run_hash",
            "ingestion_run_id",
            "content_sha256",
        ),
    )

    ingestion_run_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "ingestion_runs.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    source_uri: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    object_key: Mapped[str] = mapped_column(
        String(600),
        nullable=False,
    )

    content_sha256: Mapped[str] = mapped_column(
        String(64),
        nullable=False,
        index=True,
    )

    media_type: Mapped[str] = mapped_column(
        String(120),
        nullable=False,
    )

    http_status: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    requested_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
    )

    collected_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    source_published_at: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True),
        nullable=True,
    )

    available_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        index=True,
    )

    availability_basis: Mapped[str] = mapped_column(
        String(40),
        nullable=False,
    )

    schema_version: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="1",
    )

    byte_size: Mapped[int] = mapped_column(
        BigInteger,
        nullable=False,
    )

    ingestion_run: Mapped["IngestionRun"] = relationship(
        back_populates="snapshots",
    )
