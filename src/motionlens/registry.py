"""Rules name -> the sport that implements it.

A calibration file that does not name its rules falls back to American football.
"""

from motionlens.american_football import implementation as gridiron
from motionlens.soccer import implementation as pitch
from motionlens.sport import Sport

# The synthetic clip imports this so the rules string stays in this module.
PITCH_RULES = pitch.key

_BY_NAME: dict[str, Sport] = {pitch.key: pitch, gridiron.key: gridiron}
DEFAULT: Sport = gridiron


def get(rules: str | None) -> Sport:
    """The sport for a rules name. None selects the fallback."""
    if rules is None:
        return DEFAULT
    try:
        return _BY_NAME[rules]
    except KeyError:
        known = ", ".join(sorted(_BY_NAME))
        raise ValueError(f"unknown rules: {rules} (known: {known})") from None


def for_calibration(cal: dict) -> Sport:
    """The sport a calibration file selected, or the fallback when it has no rules entry."""
    return get(cal.get("rules"))


def list_sports() -> list[Sport]:
    """Registered sports, in the order the dashboard Rules dropdown shows them."""
    return list(_BY_NAME.values())
