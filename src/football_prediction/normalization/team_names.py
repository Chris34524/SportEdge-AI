from __future__ import annotations

from typing import Final

MX1_TEAM_ALIASES: Final[dict[str, str]] = {
    "Atletico San Luis": "Atletico San Luis",
    "Atl. San Luis": "Atletico San Luis",
    "CF Pachuca": "Pachuca",
    "Pachuca": "Pachuca",
    "Club Queretaro": "Queretaro",
    "Queretaro": "Queretaro",
    "FC Juarez": "Juarez",
    "Juarez": "Juarez",
    "Leon": "Leon",
    "Club Leon": "Leon",
    "Mazatlán": "Mazatlan FC",
    "Mazatlan FC": "Mazatlan FC",
    "U.N.A.M. - Pumas": "UNAM Pumas",
    "UNAM Pumas": "UNAM Pumas",
}


def normalize_team_name(league_code: str, team_name: str) -> str:
    """Resolve only the explicitly audited MX1 aliases."""
    if league_code != "MX1":
        return team_name
    return MX1_TEAM_ALIASES.get(team_name, team_name)