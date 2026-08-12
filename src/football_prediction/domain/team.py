from sqlalchemy import Boolean, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from football_prediction.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class Team(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    __tablename__ = "teams"

    name: Mapped[str] = mapped_column(
        String(150),
        nullable=False,
        index=True,
    )

    short_name: Mapped[str | None] = mapped_column(
        String(80),
        nullable=True,
    )

    country_code: Mapped[str | None] = mapped_column(
        String(3),
        nullable=True,
        index=True,
    )

    founded_year: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    is_active: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=True,
    )
