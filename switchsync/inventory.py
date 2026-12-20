"""Read save folders, name their games, and hash the files that matter."""

from __future__ import annotations

import ctypes
import hashlib
import json
import re
from collections import defaultdict
from ctypes import wintypes
from dataclasses import dataclass, field
from pathlib import Path

from .identity import SaveIdentity, SaveIdentityError, read_save_identity

# Files that are not part of the game save. .lock is an emulator lock file.
# ExtraData is the header used to identify the save; iCloud can rewrite header
# bytes without the farm, progress, or profile files changing, so it is not
# part of the content hash. It is still copied when a save is synchronized.
SKIP_NAMES = {".lock", "desktop.ini", "Thumbs.db"}
HEADER_NAMES = {"ExtraData0", "ExtraData1"}

# Files that are configuration or an index, not game progress. A save folder
# that holds only these is an empty stub: the game was opened, or a folder was
# copied, but no real save exists yet. Such a stub is not a save on a device.
NON_SAVE_NAMES = {
    "gameusersettings.ini",
    "savegamelist",
    "steam_autocloud.vdf",
    "settings.ini",
    "config.ini",
    "desktop.ini",
    "thumbs.db",
}
MIN_SAVE_FILE_BYTES = 64

FILE_ATTRIBUTE_OFFLINE = 0x1000
FILE_ATTRIBUTE_RECALL_ON_OPEN = 0x00040000
FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS = 0x00400000
FILE_ATTRIBUTE_REPARSE_POINT = 0x00000400
UNAVAILABLE_ATTRIBUTES = (
    FILE_ATTRIBUTE_OFFLINE
    | FILE_ATTRIBUTE_RECALL_ON_OPEN
    | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS
)

# iCloud does not overwrite a name it already has. It writes ``caption 2.jpg``
# next to ``caption.jpg``, or ``ExtraData0(1)`` next to its header. Those copies
# are not game data, and treating them as data made one side look newer than the
# other. A name only counts as such a copy when its plain partner is right there.
CONFLICT_NAME = re.compile(
    r"^(?P<base>.+?)(?: \(\d+\)|\(\d+\)| \d+)(?P<ext>\.[^.]*)?$"
)


class CloudFileUnavailable(Exception):
    """An iCloud file is still a placeholder and must not be copied."""


@dataclass
class SaveLocation:
    save_id: str
    path: Path
    identity: SaveIdentity
    game_name: str
    unavailable_files: list[str] = field(default_factory=list)

    @property
    def label(self) -> str:
        return f"{self.game_name} [{self.save_id}]"


@dataclass
class PairedSave:
    identity: SaveIdentity
    game_name: str
    icloud: SaveLocation | None
    ryujinx: SaveLocation | None

    @property
    def paired(self) -> bool:
        return self.icloud is not None and self.ryujinx is not None


def _file_attributes(path: Path) -> int | None:
    get_attributes = ctypes.windll.kernel32.GetFileAttributesW
    get_attributes.argtypes = [wintypes.LPCWSTR]
    get_attributes.restype = wintypes.DWORD
    value = get_attributes(str(path))
    if value == 0xFFFFFFFF:
        return None
    return int(value)


def _file_size_on_disk(path: Path) -> int | None:
    try:
        kernel32 = ctypes.windll.kernel32
        GetCompressedFileSizeW = kernel32.GetCompressedFileSizeW
        GetCompressedFileSizeW.argtypes = [wintypes.LPCWSTR, ctypes.POINTER(wintypes.DWORD)]
        GetCompressedFileSizeW.restype = wintypes.DWORD
        high = wintypes.DWORD(0)
        low = GetCompressedFileSizeW(str(path), ctypes.byref(high))
        if low == 0xFFFFFFFF:
            err = ctypes.get_last_error()
            if err != 0:
                return None
        return (int(high.value) << 32) + int(low)
    except Exception:
        return None


def is_cloud_placeholder(path: Path) -> bool:
    attributes = _file_attributes(path)
    if attributes is not None and (attributes & (FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS)):
        return True
    if attributes is not None and (attributes & FILE_ATTRIBUTE_REPARSE_POINT):
        try:
            logical = path.stat().st_size
        except OSError:
            return True
        ondisk = _file_size_on_disk(path)
        if logical > 0 and (ondisk is None or ondisk < logical):
            return True
    return False


def is_icloud_syncing(path: Path) -> bool:
    """True when iCloud appears to be syncing/downloading (placeholders present)."""
    try:
        if path.is_dir():
            for child in path.rglob("*"):
                if not child.is_file():
                    continue
                if is_cloud_placeholder(child):
                    return True
            return False
        if path.is_file():
            return is_cloud_placeholder(path)
    except OSError:
        return True
    return False


def load_game_names(games_dir: Path) -> dict[str, str]:
    """Read Ryujinx's per-game metadata.json files, keyed by title id."""
    names: dict[str, str] = {}
    if not games_dir.is_dir():
        return names
    for metadata_path in games_dir.glob("*/gui/metadata.json"):
        title_id = metadata_path.parents[1].name.lower()
        try:
            payload = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        title = payload.get("title")
        if isinstance(title, str) and title.strip():
            names[title_id] = title.strip()
    return names


def is_header_name(name: str) -> bool:
    """True for a save header, including a renamed one such as ExtraData0(1)."""
    return name.startswith("ExtraData")


def conflict_base(relative: str) -> str | None:
    """The plain name an iCloud conflict copy shadows, or None."""
    folder, _, name = relative.rpartition("/")
    match = CONFLICT_NAME.match(name)
    if match is None:
        return None
    base = f"{match.group('base')}{match.group('ext') or ''}"
    return f"{folder}/{base}" if folder else base


def drop_conflict_copies(files: dict[str, Path]) -> dict[str, Path]:
    """Remove iCloud copies whose plain partner is in the same folder."""
    names = set(files)
    return {
        relative: path
        for relative, path in files.items()
        if conflict_base(relative) not in names
    }


def content_files(save_dir: Path, icloud: bool = False) -> dict[str, Path]:
    """Game files inside a save, relative to the save-id folder.

    Commit directories ``0`` and ``1`` are included. The lock file and the
    ExtraData headers are not. With ``icloud``, copies that iCloud made to
    avoid overwriting a name are left out too.
    """
    files: dict[str, Path] = {}
    for path in save_dir.rglob("*"):
        if not path.is_file() or path.name in SKIP_NAMES or is_header_name(path.name):
            continue
        files[path.relative_to(save_dir).as_posix()] = path
    if icloud:
        files = drop_conflict_copies(files)
    return files


def has_real_save(location: SaveLocation) -> bool:
    """True when the save holds real game progress.

    A header-only folder and a folder with only configuration files (an
    empty stub) are not a save on that device. A game is listed only when
    both devices hold real progress.
    """
    try:
        files = content_files(location.path, icloud=True)
    except OSError:
        return False
    for path in files.values():
        if path.name.lower() in NON_SAVE_NAMES:
            continue
        try:
            if path.stat().st_size >= MIN_SAVE_FILE_BYTES:
                return True
        except OSError:
            continue
    return False


def has_content(location: SaveLocation) -> bool:
    """True when the save folder holds game files, not only a header.

    A folder with an ExtraData header and nothing else is not a save: it is a
    leftover from a folder that was made but never written. Treating it as a
    real copy made a game look present on a device that never ran it.
    """
    try:
        return any(True for _ in content_files(location.path, icloud=True))
    except OSError:
        return False


def scan_saves(
    save_root: Path,
    game_names: dict[str, str],
    repair: bool = False,
    quarantine_root: Path | None = None,
) -> list[SaveLocation]:
    SHAPE_CACHE.clear()
    locations: list[SaveLocation] = []
    if not save_root.is_dir():
        return locations
    for child in sorted(save_root.iterdir(), key=lambda item: item.name):
        if not child.is_dir():
            continue
        try:
            identity = read_save_identity(
                child, repair=repair, quarantine_root=quarantine_root
            )
        except SaveIdentityError:
            continue
        unavailable = [
            path.relative_to(child).as_posix()
            for path in child.rglob("*")
            if path.is_file() and is_cloud_placeholder(path)
        ]
        locations.append(
            SaveLocation(
                save_id=child.name,
                path=child,
                identity=identity,
                game_name=game_names.get(identity.title_id, identity.title_id),
                unavailable_files=unavailable,
            )
        )
    return locations


def _make_pair(
    icloud: SaveLocation | None, ryujinx: SaveLocation | None
) -> PairedSave:
    """Build one pair. The Ryujinx identity is the state key, so the baseline
    recorded before this version still matches."""
    present = [item for item in (icloud, ryujinx) if item is not None]
    identity = ryujinx.identity if ryujinx is not None else icloud.identity  # type: ignore[union-attr]
    title_id = present[0].identity.title_id
    named = [item.game_name for item in present if item.game_name != title_id]
    game_name = named[0] if named else title_id
    return PairedSave(
        identity=identity,
        game_name=game_name,
        icloud=icloud,
        ryujinx=ryujinx,
    )


@dataclass(frozen=True)
class SaveShape:
    """The files of a save, by relative name and size.

    Two folders that hold the same game hold the same file names, whatever the
    title id inside the header says. That is what the window compares.
    """

    sizes: dict[str, int]

    @property
    def names(self) -> set[str]:
        return set(self.sizes)


SHAPE_CACHE: dict[str, SaveShape] = {}


def save_shape(location: SaveLocation) -> SaveShape:
    """Read the file names and sizes of a save, once per folder path."""
    cached = SHAPE_CACHE.get(str(location.path))
    if cached is not None:
        return cached
    sizes: dict[str, int] = {}
    for relative, path in content_files(location.path, icloud=True).items():
        try:
            sizes[relative] = path.stat().st_size
        except OSError:
            continue
    shape = SaveShape(sizes=sizes)
    SHAPE_CACHE[str(location.path)] = shape
    return shape


def _overlap(left: SaveShape, right: SaveShape) -> tuple[float, float]:
    """How much two saves look alike: name overlap, and size agreement."""
    left_names, right_names = left.names, right.names
    if not left_names and not right_names:
        return 0.0, 0.0
    shared = left_names & right_names
    union = left_names | right_names
    jaccard = len(shared) / len(union) if union else 0.0
    if not shared:
        return 0.0, 0.0
    same_size = sum(
        1 for name in shared if left.sizes.get(name) == right.sizes.get(name)
    )
    return jaccard, same_size / len(shared)


def _shape_identical(left: SaveLocation, right: SaveLocation) -> bool:
    """True when both saves hold exactly the same file names and sizes."""
    left_shape = save_shape(left)
    right_shape = save_shape(right)
    if not left_shape.names or not right_shape.names:
        return False
    return left_shape.sizes == right_shape.sizes


def _freshness(location: SaveLocation) -> float:
    """Newest write time of the save's content files."""
    newest = 0.0
    for path in content_files(location.path, icloud=True).values():
        try:
            newest = max(newest, path.stat().st_mtime)
        except OSError:
            continue
    if newest == 0.0:
        try:
            newest = location.path.stat().st_mtime
        except OSError:
            newest = 0.0
    return newest


def _newest_save(locations: list[SaveLocation]) -> SaveLocation:
    """The folder the game is most likely using right now.

    A game can own more than one save folder with the same title id, for
    example a stale folder left by an earlier sync. The emulator writes its
    live save last, so the newest folder is the one to pair. Picking by
    content alone matched the phone save with an old copy and reported the
    game as synced while the real PC save sat untouched in another folder.
    """
    return max(locations, key=lambda item: (_freshness(item), item.save_id))


def pair_saves(
    icloud_saves: list[SaveLocation],
    ryujinx_saves: list[SaveLocation],
) -> tuple[list[PairedSave], list[str]]:
    """Pair the two sides by the save identity inside each save.

    The identity is read from the save header: title id, save type and save
    index. The folder name is never used. When a game owns several folders
    with the same identity, the newest folder on each side is the live save
    and is paired; the others are left alone and reported.

    Some MelonX saves carry a different title id than Ryujinx. As a fallback
    only, two leftover folders pair when they hold exactly the same file
    names and sizes. A partial match is never enough.
    """
    problems: list[str] = []
    groups: dict[str, tuple[list[SaveLocation], list[SaveLocation]]] = {}
    for save in icloud_saves:
        groups.setdefault(save.identity.pair_key, ([], []))[0].append(save)
    for save in ryujinx_saves:
        groups.setdefault(save.identity.pair_key, ([], []))[1].append(save)

    pairs: list[PairedSave] = []
    paired_titles: set[str] = set()
    left_cloud: list[SaveLocation] = []
    left_pc: list[SaveLocation] = []
    for key in sorted(groups):
        clouds, pcs = groups[key]
        if clouds and pcs:
            chosen_cloud = _newest_save(clouds)
            chosen_pc = _newest_save(pcs)
            pairs.append(_make_pair(chosen_cloud, chosen_pc))
            paired_titles.add(chosen_pc.identity.title_id)
            left_cloud.extend(save for save in clouds if save is not chosen_cloud)
            left_pc.extend(save for save in pcs if save is not chosen_pc)
        else:
            left_cloud.extend(clouds)
            left_pc.extend(pcs)

    # Fallback for a header title id that differs between MelonX and Ryujinx.
    # Only an exact file-name and size match is proof enough.
    unmatched_cloud: list[SaveLocation] = []
    available_pc = list(left_pc)
    for cloud in left_cloud:
        match = next(
            (pc for pc in available_pc if _shape_identical(cloud, pc)), None
        )
        if match is None:
            unmatched_cloud.append(cloud)
        else:
            available_pc.remove(match)
            pairs.append(_make_pair(cloud, match))
            paired_titles.add(match.identity.title_id)
    left_pc = available_pc
    left_cloud = unmatched_cloud

    by_title: dict[str, list[tuple[SaveLocation, bool]]] = defaultdict(list)
    for save in left_cloud:
        by_title[save.identity.title_id].append((save, True))
    for save in left_pc:
        by_title[save.identity.title_id].append((save, False))

    for title in sorted(by_title):
        group = by_title[title]
        cloud_group = [save for save, is_cloud in group if is_cloud]
        pc_group = [save for save, is_cloud in group if not is_cloud]
        if title in paired_titles:
            # A second folder for a game that is already paired. Report it and
            # leave it out, so the game is not listed twice.
            sample = group[0][0]
            problems.append(
                f"{sample.game_name}: a second save folder was found and was "
                "left alone. Only the paired copy is synced."
            )
            continue
        if len(cloud_group) > 1 or len(pc_group) > 1:
            sample = group[0][0]
            problems.append(
                f"{sample.game_name} ({sample.identity.describe()}) appears more "
                "than once on one side; those saves were left untouched."
            )
            continue
        pairs.append(
            _make_pair(
                cloud_group[0] if cloud_group else None,
                pc_group[0] if pc_group else None,
            )
        )

    pairs.sort(key=lambda item: (item.game_name.lower(), item.identity.key))
    return pairs, problems


def hash_file(path: Path) -> str:
    if is_cloud_placeholder(path):
        raise CloudFileUnavailable(str(path))
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_tree(files: dict[str, Path]) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for relative, path in sorted(files.items()):
        hashes[relative] = hash_file(path)
    return hashes


def hashes_match(left: dict[str, str], right: dict[str, str]) -> bool:
    return left == right
