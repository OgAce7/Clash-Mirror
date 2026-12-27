"""Load the class list from emotes.yaml."""

from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Emote:
    label: str
    image: Path | None
    sound: Path | None
    cooldown: float


def load_emotes(path: Path = ROOT / "emotes.yaml") -> list[Emote]:
    try:
        entries = yaml.safe_load(path.read_text(encoding="utf-8"))["emotes"]
        emotes = [
            Emote(
                label=str(e["label"]),
                image=ROOT / e["image"] if e.get("image") else None,
                sound=ROOT / e["sound"] if e.get("sound") else None,
                cooldown=float(e.get("cooldown", 0)),
            )
            for e in entries
        ]
    except (OSError, yaml.YAMLError, KeyError, TypeError, ValueError) as err:
        raise SystemExit(f"Cannot load {path}: {err!r}")
    labels = [e.label for e in emotes]
    if not labels or len(set(labels)) != len(labels):
        raise SystemExit(f"{path} needs at least one emote and unique labels.")
    return emotes
