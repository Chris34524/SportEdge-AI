from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from football_prediction.db.session import SessionLocal
from football_prediction.domain.competition import Competition, Season


def test_competition_code_is_unique() -> None:
    unique_code = f"TEST-{uuid4()}"

    with SessionLocal() as session:
        first = Competition(
            name="Competition Test",
            code=unique_code,
            competition_type="league",
        )

        session.add(first)
        session.commit()

        duplicate = Competition(
            name="Competition Duplicate Test",
            code=unique_code,
            competition_type="league",
        )

        session.add(duplicate)

        with pytest.raises(IntegrityError):
            session.commit()

        session.rollback()

        persisted = session.scalar(
            select(func.count())
            .select_from(Competition)
            .where(Competition.code == unique_code)
        )

        assert persisted == 1

        session.delete(first)
        session.commit()


def test_seasons_are_deleted_with_competition() -> None:
    unique_code = f"CASCADE-{uuid4()}"

    with SessionLocal() as session:
        competition = Competition(
            name="Cascade Competition Test",
            code=unique_code,
            competition_type="league",
        )

        session.add(competition)
        session.flush()

        competition_id = competition.id

        season = Season(
            competition_id=competition_id,
            name="Cascade Season Test",
        )

        session.add(season)
        session.commit()

        count_before = session.scalar(
            select(func.count())
            .select_from(Season)
            .where(Season.competition_id == competition_id)
        )

        assert count_before == 1

        session.delete(competition)
        session.commit()

        count_after = session.scalar(
            select(func.count())
            .select_from(Season)
            .where(Season.competition_id == competition_id)
        )

        assert count_after == 0
