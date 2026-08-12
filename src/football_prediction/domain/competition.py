from datetime import date
from uuid import UUID

from sqlalchemy import (
    Boolean,
    ForeignKey,
    String,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from football_prediction.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class Competition(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    __tablename__ = "competitions"

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
    )

    code: Mapped[str | None] = mapped_column(
        String(50),
        nullable=True,
        unique=True,
        index=True,
    )

    country_code: Mapped[str | None] = mapped_column(
        String(3),
        nullable=True,
        index=True,
    )

    competition_type: Mapped[str] = mapped_column(
        String(30),
        nullable=False,
        default="league",
    )

    seasons: Mapped[list["Season"]] = relationship(
        back_populates="competition",
        cascade="all, delete-orphan",
    )


class Season(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    __tablename__ = "seasons"

    __table_args__ = (
        UniqueConstraint(
            "competition_id",
            "name",
            name="uq_seasons_competition_name",
        ),
    )

    competition_id: Mapped[UUID] = mapped_column(
        ForeignKey(
            "competitions.id",
            ondelete="CASCADE",
        ),
        nullable=False,
        index=True,
    )

    name: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    start_date: Mapped[date | None] = mapped_column(
        nullable=True,
    )

    end_date: Mapped[date | None] = mapped_column(
        nullable=True,
    )

    is_current: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )

    competition: Mapped["Competition"] = relationship(
        back_populates="seasons",
    )
