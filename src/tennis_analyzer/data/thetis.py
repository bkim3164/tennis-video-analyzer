"""THETIS dataset layout: classes, actors, and filename parsing.

THETIS (Three dimEnsional TennIs Shots, Gourgari et al., CVPR-W 2013) is
hosted at https://github.com/THETIS-dataset/dataset. The RGB portion is 1,980
Kinect clips — 55 subjects x 12 stroke classes x 2-4 repetitions — laid out
as ``VIDEO_RGB/<class_dir>/p{actor}_{token}_s{seq}.avi``. Two facts about
the dataset drive this module:

- **Skill is encoded in the actor index**: p1-p31 are beginners, p32-p55 are
  experts. That labeling is what makes the ExpertScorer trainable.
- **Each clip contains exactly one stroke**, so preprocessing needs no
  segmentation — just a window centered on the swing.

v1 trains on 4 of the 12 classes (forehand, backhand, two-handed backhand,
serve); the full mapping is kept so expanding later is a one-line change.
"""

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

#: GitHub repository hosting the dataset.
THETIS_REPO_URL: str = "https://github.com/THETIS-dataset/dataset"

#: Directory inside the repo holding the RGB clips used for pose extraction.
RGB_DIR: str = "VIDEO_RGB"

#: Actor indices at or below this are beginners; above are experts.
MAX_BEGINNER_ACTOR: int = 31

#: Number of subjects in the dataset (actors p1..p55).
N_ACTORS: int = 55


class StrokeClass(str, Enum):  # noqa: UP042 - (str, Enum) keeps 3.10 envs working
    """Canonical stroke class names used throughout the project.

    A ``str`` subclass (rather than 3.11's ``StrEnum``) so comparisons and
    serialization work naturally while keeping 3.10 compatibility.
    """

    BACKHAND = "backhand"
    BACKHAND_2H = "backhand2h"
    BACKHAND_SLICE = "backhand_slice"
    BACKHAND_VOLLEY = "backhand_volley"
    FOREHAND_FLAT = "forehand_flat"
    FOREHAND_OPEN = "forehand_open"
    FOREHAND_SLICE = "forehand_slice"
    FOREHAND_VOLLEY = "forehand_volley"
    SERVE_FLAT = "serve_flat"
    SERVE_KICK = "serve_kick"
    SERVE_SLICE = "serve_slice"
    SMASH = "smash"

    def __str__(self) -> str:
        """Return the bare value (``"backhand"``), matching StrEnum."""
        return self.value


#: Repo subdirectory of ``VIDEO_RGB`` for each class (verified against the
#: actual repo tree).
CLASS_TO_SUBDIR: dict[StrokeClass, str] = {
    StrokeClass.BACKHAND: "backhand",
    StrokeClass.BACKHAND_2H: "backhand2hands",
    StrokeClass.BACKHAND_SLICE: "backhand_slice",
    StrokeClass.BACKHAND_VOLLEY: "backhand_volley",
    StrokeClass.FOREHAND_FLAT: "forehand_flat",
    StrokeClass.FOREHAND_OPEN: "forehand_openstands",
    StrokeClass.FOREHAND_SLICE: "forehand_slice",
    StrokeClass.FOREHAND_VOLLEY: "forehand_volley",
    StrokeClass.SERVE_FLAT: "flat_service",
    StrokeClass.SERVE_KICK: "kick_service",
    StrokeClass.SERVE_SLICE: "slice_service",
    StrokeClass.SMASH: "smash",
}

#: Filename token for each class (e.g. ``p10_backhand2h_s1.avi``).
CLASS_TO_TOKEN: dict[StrokeClass, str] = {
    StrokeClass.BACKHAND: "backhand",
    StrokeClass.BACKHAND_2H: "backhand2h",
    StrokeClass.BACKHAND_SLICE: "bslice",
    StrokeClass.BACKHAND_VOLLEY: "bvolley",
    StrokeClass.FOREHAND_FLAT: "foreflat",
    StrokeClass.FOREHAND_OPEN: "foreopen",
    StrokeClass.FOREHAND_SLICE: "fslice",
    StrokeClass.FOREHAND_VOLLEY: "fvolley",
    StrokeClass.SERVE_FLAT: "serflat",
    StrokeClass.SERVE_KICK: "serkick",
    StrokeClass.SERVE_SLICE: "serslice",
    StrokeClass.SMASH: "smash",
}

_TOKEN_TO_CLASS: dict[str, StrokeClass] = {v: k for k, v in CLASS_TO_TOKEN.items()}

#: The classes v1 trains on (PLAN.md: expand toward all 12 if accuracy holds).
V1_CLASSES: tuple[StrokeClass, ...] = (
    StrokeClass.FOREHAND_FLAT,
    StrokeClass.BACKHAND,
    StrokeClass.BACKHAND_2H,
    StrokeClass.SERVE_FLAT,
)

_CLIP_NAME_RE = re.compile(r"^p(?P<actor>\d+)_(?P<token>[a-z0-9]+)_s(?P<seq>\d+)\.avi$")


@dataclass(frozen=True)
class ThetisClip:
    """Identity and labels of one THETIS clip, parsed from its filename.

    Attributes:
        actor: Subject index (1-55).
        stroke: Canonical stroke class.
        sequence: Repetition index for this actor/class pair.
        path: Location of the clip on disk, when known.
    """

    actor: int
    stroke: StrokeClass
    sequence: int
    path: Path | None = None

    @property
    def is_expert(self) -> bool:
        """Whether the actor is in the expert group (p32-p55)."""
        return self.actor > MAX_BEGINNER_ACTOR

    @property
    def clip_id(self) -> str:
        """Stable identifier used for cache filenames (no extension)."""
        return f"p{self.actor}_{CLASS_TO_TOKEN[self.stroke]}_s{self.sequence}"


def parse_clip_name(name: str | Path) -> ThetisClip:
    """Parse a THETIS filename like ``p10_foreflat_s2.avi`` into labels.

    Args:
        name: Bare filename or full path of an RGB clip.

    Returns:
        The parsed :class:`ThetisClip`, with ``path`` set when a path with a
        parent directory was given.

    Raises:
        ValueError: If the filename doesn't match the THETIS convention or
            uses an unknown stroke token or out-of-range actor.
    """
    path = Path(name)
    match = _CLIP_NAME_RE.match(path.name)
    if match is None:
        raise ValueError(f"not a THETIS clip name: {path.name!r}")
    token = match["token"]
    stroke = _TOKEN_TO_CLASS.get(token)
    if stroke is None:
        raise ValueError(f"unknown stroke token {token!r} in {path.name!r}")
    actor = int(match["actor"])
    if not 1 <= actor <= N_ACTORS:
        raise ValueError(f"actor p{actor} out of range 1..{N_ACTORS} in {path.name!r}")
    return ThetisClip(
        actor=actor,
        stroke=stroke,
        sequence=int(match["seq"]),
        path=path if path.name != str(name) else None,
    )


def clip_path(root: Path | str, clip: ThetisClip) -> Path:
    """Locate a clip's ``.avi`` inside a THETIS checkout.

    The inverse of :func:`parse_clip_name`: given labels, produce the path.
    Needed whenever an analysis has only a ``clip_id`` (the cache and every
    metrics file use ids, not paths) but a human wants to *watch* the clip.

    Args:
        root: Directory containing ``VIDEO_RGB/``.
        clip: Parsed clip (its ``path`` field is ignored).

    Returns:
        Expected path of the source video; not checked for existence, since
        the sparse checkout may not include the clip's class.
    """
    return Path(root) / RGB_DIR / CLASS_TO_SUBDIR[clip.stroke] / f"{clip.clip_id}.avi"


def iter_rgb_clips(root: Path, classes: tuple[StrokeClass, ...] | None = None) -> list[ThetisClip]:
    """List downloaded RGB clips under a THETIS checkout, sorted by id.

    Args:
        root: Directory containing ``VIDEO_RGB/`` (as produced by
            :mod:`tennis_analyzer.data.download`).
        classes: Restrict to these classes; ``None`` means all present.

    Returns:
        Parsed clips with ``path`` set. Files that don't parse are skipped —
        the dataset ships a few strays and they carry no labels we can trust.
    """
    wanted = set(classes) if classes is not None else None
    clips = []
    for avi in sorted((root / RGB_DIR).glob("*/*.avi")):
        try:
            clip = parse_clip_name(avi)
        except ValueError:
            continue
        if wanted is None or clip.stroke in wanted:
            clips.append(clip)
    return clips
