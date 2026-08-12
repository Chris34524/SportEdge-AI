from sqlalchemy import Float, Integer, String
from sqlalchemy.orm import Mapped, mapped_column

from football_prediction.db.base import (
    Base,
    TimestampMixin,
    UUIDPrimaryKeyMixin,
)


class Venue(
    UUIDPrimaryKeyMixin,
    TimestampMixin,
    Base,
):
    __tablename__ = "venues"

    name: Mapped[str] = mapped_column(
        String(180),
        nullable=False,
        index=True,
    )

    city: Mapped[str | None] = mapped_column(
        String(120),
        nullable=True,
    )

    country_code: Mapped[str | None] = mapped_column(
        String(3),
        nullable=True,
        index=True,
    )

    latitude: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    longitude: Mapped[float | None] = mapped_column(
        Float,
        nullable=True,
    )

    altitude_m: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    capacity: Mapped[int | None] = mapped_column(
        Integer,
        nullable=True,
    )

    timezone: Mapped[str | None] = mapped_column(
        String(60),
        nullable=True,
    )
