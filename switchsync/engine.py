"""Decide whether a paired save should be pulled, pushed, or left alone."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from .backup import (
    SyncIOError,
    apply_snapshot,
    copy_verified,
    files_to_transfer,
    free_bytes,
    new_backup_dir,
    prune_history,
    snapshot_save,
)
from .inventory import (
    SKIP_NAMES,
    CloudFileUnavailable,
    PairedSave,
    content_files,
    hash_tree,
)
from .logging_setup import Logger
from .state import SaveBaseline, SyncState


OPEN = "open"
CLOSE = "close"

# Results that do not write save files.
READ_ONLY_RESULTS = {
    "unchanged",
    "conflict",
    "keep_local",
    "icloud_ahead",
    "unavailable",
    "one_sided",
    "skipped",
    "establish_baseline",
}


@dataclass
class Plan:
    identity_key: str
    game_name: str
    action: str
    detail: str
    icloud_save_id: str = ""
    ryujinx_save_id: str = ""
    icloud_files: dict[str, str] | None = None
    ryujinx_files: dict[str, str] | None = None
    new_save_id: str = ""
    new_save_path: str = ""


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _slug(name: str, title_id: str) -> str:
    cleaned = "".join(char.lower() if char.isalnum() else "-" for char in name)
    while "--" in cleaned:
        cleaned = cleaned.replace("--", "-")
    return f"{cleaned.strip('-')}-{title_id[-8:]}"


def _newest_action(event: str, newest: str) -> str:
    """Return the copy action for the newest side, if this event may copy."""
    if event == OPEN:
        return "pull" if newest == "icloud" else "keep_local"
    if event == CLOSE:
        return "push" if newest == "ryujinx" else "icloud_ahead"
    raise ValueError(f"unknown event {event}")


def classify(
    icloud_files: dict[str, str],
    ryujinx_files: dict[str, str],
    baseline: SaveBaseline | None,
    event: str,
    newest: str = "icloud",
) -> str:
    """Return the action for one save.

    ``event`` is ``open`` (Ryujinx started; pull only) or ``close``
    (Ryujinx exited; push only). ``newest`` names the side that holds the
    newest save files, and it decides which copy wins whenever the two sides
    differ. A copy is only ever written in the direction its event allows, so
    a newer PC save is never pushed while Ryujinx opens and a newer iCloud
    save is never pulled while Ryujinx closes.
    """
    if baseline is None:
        if icloud_files == ryujinx_files:
            return "establish_baseline"
        return _newest_action(event, newest)

    if icloud_files == ryujinx_files:
        if icloud_files == baseline.icloud_files and ryujinx_files == baseline.ryujinx_files:
            return "unchanged"
        return "establish_baseline"

    icloud_changed = icloud_files != baseline.icloud_files
    ryujinx_changed = ryujinx_files != baseline.ryujinx_files
    if not icloud_changed and not ryujinx_changed:
        # The two sides differ but neither moved from the baseline, which was
        # recorded while they differed. Pick the newest again.
        return _newest_action(event, newest)
    if icloud_changed and ryujinx_changed:
        # Both sides moved. The newest copy wins; the other one is backed up.
        return _newest_action(event, newest)
    if event == OPEN:
        return "pull" if icloud_changed else "keep_local"
    return "push" if ryujinx_changed else "icloud_ahead"


def newest_mtime(save_dir: Path, icloud: bool = False) -> float:
    """Newest write time of the files in a save, read one by one.

    The folder time is not a reliable answer. iCloud on Windows rewrites the
    parent folder less often than the files inside it, and a synced folder can
    show a date that is hours or days old. So every file is read directly,
    including the ExtraData headers, because a save writes them with its
    content. The folder time is used only when the folder holds no file.
    """
    times: list[float] = []
    for path in content_files(save_dir, icloud=icloud).values():
        try:
            times.append(path.stat().st_mtime)
        except OSError:
            continue
    if not times:
        # A save with no content file (a header-only save): read the header.
        for path in save_dir.rglob("*"):
            if not path.is_file() or path.name in SKIP_NAMES:
                continue
            try:
                times.append(path.stat().st_mtime)
            except OSError:
                continue
    if not times:
        try:
            times.append(save_dir.stat().st_mtime)
        except OSError:
            times.append(0.0)
    return max(times)


def _stamp(value: float) -> str:
    return datetime.fromtimestamp(value).strftime("%Y-%m-%d %H:%M")


def next_free_save_id(root: Path) -> str:
    """Lowest save-id folder name that ``root`` does not use yet."""
    used: set[int] = set()
    if root.is_dir():
        for child in root.iterdir():
            if not child.is_dir() or len(child.name) != 16:
                continue
            try:
                used.add(int(child.name, 16))
            except ValueError:
                continue
    # Save ids start at 1; 0 is not used by either emulator.
    value = 1
    while value in used:
        value += 1
    return f"{value:016x}"


def _one_sided_plan(
    pair: PairedSave,
    event: str,
    icloud_root: Path | None,
    ryujinx_root: Path | None,
) -> Plan:
    """Copy a save that only one side has into a new folder on the other side."""
    missing_icloud = pair.icloud is None
    source = pair.ryujinx if missing_icloud else pair.icloud
    assert source is not None
    missing_name = "iCloud" if missing_icloud else "Ryujinx"
    present_name = "Ryujinx" if missing_icloud else "iCloud"
    detail = f"Save exists only on {present_name}; no {missing_name} folder for this title."
    target_root = icloud_root if missing_icloud else ryujinx_root
    # A new Ryujinx folder is a pull, which only the open event may do. A new
    # iCloud folder is a push, which only the close event may do.
    allowed = event == (CLOSE if missing_icloud else OPEN)
    if target_root is None or not allowed:
        if target_root is not None:
            detail += (
                " It will be copied when Ryujinx closes."
                if missing_icloud
                else " It will be copied when Ryujinx opens."
            )
        return Plan(
            identity_key=pair.identity.key,
            game_name=pair.game_name,
            action="one_sided",
            detail=detail,
            icloud_save_id=pair.icloud.save_id if pair.icloud else "",
            ryujinx_save_id=pair.ryujinx.save_id if pair.ryujinx else "",
        )
    new_id = next_free_save_id(target_root)
    return Plan(
        identity_key=pair.identity.key,
        game_name=pair.game_name,
        action="create",
        detail=(
            f"Save exists only on {present_name}. A new {missing_name} folder "
            f"{new_id} will be created from it."
        ),
        icloud_save_id=pair.icloud.save_id if pair.icloud else "",
        ryujinx_save_id=pair.ryujinx.save_id if pair.ryujinx else "",
        new_save_id=new_id,
        new_save_path=str(target_root / new_id),
    )


def inspect_pair(
    pair: PairedSave,
    baseline: SaveBaseline | None,
    event: str,
    icloud_root: Path | None = None,
    ryujinx_root: Path | None = None,
) -> Plan:
    if pair.icloud is None or pair.ryujinx is None:
        return _one_sided_plan(pair, event, icloud_root, ryujinx_root)
    if pair.icloud.unavailable_files or pair.ryujinx.unavailable_files:
        return Plan(
            identity_key=pair.identity.key,
            game_name=pair.game_name,
            action="unavailable",
            detail="iCloud files are not fully downloaded. Nothing was changed.",
            icloud_save_id=pair.icloud.save_id,
            ryujinx_save_id=pair.ryujinx.save_id,
        )
    try:
        icloud_hashes = hash_tree(content_files(pair.icloud.path, icloud=True))
        ryujinx_hashes = hash_tree(content_files(pair.ryujinx.path))
    except CloudFileUnavailable as exc:
        return Plan(
            identity_key=pair.identity.key,
            game_name=pair.game_name,
            action="unavailable",
            detail=f"iCloud file is not local: {exc}",
            icloud_save_id=pair.icloud.save_id,
            ryujinx_save_id=pair.ryujinx.save_id,
        )
    except OSError as exc:
        return Plan(
            identity_key=pair.identity.key,
            game_name=pair.game_name,
            action="unavailable",
            detail=f"Could not read the save: {exc}",
            icloud_save_id=pair.icloud.save_id,
            ryujinx_save_id=pair.ryujinx.save_id,
        )
    icloud_time = newest_mtime(pair.icloud.path, icloud=True)
    ryujinx_time = newest_mtime(pair.ryujinx.path)
    newest = "ryujinx" if ryujinx_time > icloud_time else "icloud"
    action = classify(icloud_hashes, ryujinx_hashes, baseline, event, newest)
    detail = _detail(
        action,
        icloud_hashes,
        ryujinx_hashes,
        pair,
        newest,
        icloud_time,
        ryujinx_time,
    )
    return Plan(
        identity_key=pair.identity.key,
        game_name=pair.game_name,
        action=action,
        detail=detail,
        icloud_save_id=pair.icloud.save_id,
        ryujinx_save_id=pair.ryujinx.save_id,
        icloud_files=icloud_hashes,
        ryujinx_files=ryujinx_hashes,
    )


def _names(items: list[str], limit: int = 12) -> str:
    if not items:
        return "none"
    if len(items) <= limit:
        return ", ".join(items)
    hidden = len(items) - limit
    return ", ".join(items[:limit]) + f", and {hidden} more"


def _detail(
    action: str,
    icloud_hashes: dict[str, str],
    ryujinx_hashes: dict[str, str],
    pair: PairedSave,
    newest: str = "icloud",
    icloud_time: float = 0.0,
    ryujinx_time: float = 0.0,
) -> str:
    icloud_only = sorted(set(icloud_hashes) - set(ryujinx_hashes))
    ryujinx_only = sorted(set(ryujinx_hashes) - set(icloud_hashes))
    changed = sorted(
        name
        for name in set(icloud_hashes) & set(ryujinx_hashes)
        if icloud_hashes[name] != ryujinx_hashes[name]
    )
    folders = (
        f"iCloud {pair.icloud.save_id} <-> Ryujinx {pair.ryujinx.save_id}"
        if pair.icloud and pair.ryujinx
        else ""
    )
    icloud_stamp = _stamp(icloud_time)
    ryujinx_stamp = _stamp(ryujinx_time)
    if newest == "icloud":
        ordering = f"The iCloud save is newer ({icloud_stamp}) than the Ryujinx save ({ryujinx_stamp})"
    else:
        ordering = f"The Ryujinx save is newer ({ryujinx_stamp}) than the iCloud save ({icloud_stamp})"
    difference = (
        f"Changed: {_names(changed)}. Only on iCloud: {_names(icloud_only)}. "
        f"Only on Ryujinx: {_names(ryujinx_only)}."
    )
    if action == "unchanged":
        return f"{folders}. Save files match the last synchronization."
    if action == "establish_baseline":
        return f"{folders}. Both copies already match. A baseline can be recorded without copying."
    if action == "pull":
        return (
            f"{folders}. {ordering}. The newest copy will be pulled into Ryujinx. "
            f"{difference}"
        )
    if action == "push":
        return (
            f"{folders}. {ordering}. The newest copy will be pushed into iCloud. "
            f"{difference}"
        )
    if action == "keep_local":
        return (
            f"{folders}. {ordering}. It stays in place and is not pushed while "
            f"Ryujinx opens. {difference}"
        )
    if action == "icloud_ahead":
        return (
            f"{folders}. {ordering}. It stays in place and is not pulled while "
            f"Ryujinx closes. {difference}"
        )
    if action == "conflict":
        return (
            f"{folders}. Both copies changed. Both were left in place. "
            f"Changed: {_names(changed)}. Only on iCloud: {_names(icloud_only)}. "
            f"Only on Ryujinx: {_names(ryujinx_only)}."
        )
    return folders


def _record(state: SyncState, plan: Plan, status: str, direction: str) -> None:
    assert plan.icloud_files is not None and plan.ryujinx_files is not None
    title_id = plan.identity_key.split("|", 1)[0]
    state.saves[plan.identity_key] = SaveBaseline(
        identity_key=plan.identity_key,
        title_id=title_id,
        game_name=plan.game_name,
        icloud_save_id=plan.icloud_save_id,
        ryujinx_save_id=plan.ryujinx_save_id,
        icloud_files=plan.icloud_files,
        ryujinx_files=plan.ryujinx_files,
        last_sync_utc=_now(),
        direction=direction,
        status=status,
    )


def _directories(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_dir()
    }


def _conflict_copy(relative: str, source_names: set[str]) -> bool:
    """True when ``relative`` is a numbered copy of a file being synced."""
    from .inventory import conflict_base

    base = conflict_base(relative)
    return base is not None and base in source_names


def transfer(
    source: Path,
    destination: Path,
    backup_root: Path,
    slug: str,
    keep: int,
    minimum_free: int,
    source_is_icloud: bool = False,
) -> tuple[list[str], Path]:
    """Make the destination save match the source.

    The destination folder name is not changed. A backup of the destination is
    written first. If verification fails, that backup is copied back. Files
    removed from the live save remain in the backup.
    """
    source_files = files_to_transfer(source, icloud=source_is_icloud)
    source_names = set(source_files)

    # If destination already has exactly the same content, don't copy anything.
    try:
        dest_files = files_to_transfer(destination)
        dest_relevant = {
            rel: path for rel, path in dest_files.items()
            if not _conflict_copy(rel, source_names)
        }
        if set(dest_relevant.keys()) == set(source_files.keys()):
            same = True
            for rel, src_path in source_files.items():
                dst_path = dest_relevant[rel]
                try:
                    if dst_path.stat().st_size != src_path.stat().st_size:
                        same = False
                        break
                    if hash_tree_one(dst_path) != hash_tree_one(src_path):
                        same = False
                        break
                except OSError:
                    same = False
                    break
            # also no extra conflict copies to clean up
            if same and len(dest_files) == len(dest_relevant):
                return [], None
    except Exception:
        # Fall back to normal transfer on any inspection error.
        pass

    # Never copy while iCloud is syncing/downloading (placeholders present).
    from .inventory import is_icloud_syncing
    if is_icloud_syncing(source) or is_icloud_syncing(destination):
        raise SyncIOError("iCloud is syncing this save right now. Nothing was copied.")

    needed = sum(path.stat().st_size for path in source_files.values())
    if free_bytes(destination) < needed + minimum_free:
        raise SyncIOError(
            f"Not enough free disk space to copy {source.name} with a backup."
        )
    backup = snapshot_save(destination, new_backup_dir(backup_root, slug))
    written: list[str] = []
    try:
        for relative in _directories(source):
            (destination / relative).mkdir(parents=True, exist_ok=True)
        for relative, path in sorted(source_files.items()):
            dst = destination / relative
            # Skip copy when destination already has the exact same content.
            if dst.exists() and dst.is_file():
                try:
                    same_size = dst.stat().st_size == path.stat().st_size
                except OSError:
                    same_size = False
                if same_size:
                    try:
                        if hash_tree_one(dst) == hash_tree_one(path):
                            continue
                    except Exception:
                        pass
            copy_verified(path, dst)
            written.append(relative)
        for relative, path in files_to_transfer(destination).items():
            # Remove stale files and numbered conflict copies of synced files so
            # iCloud/Explorer naming never leaves " (2)" duplicates behind.
            if relative not in source_files or _conflict_copy(relative, source_names):
                path.unlink()
        source_dirs = _directories(source)
        for relative in sorted(_directories(destination), key=len, reverse=True):
            if relative in source_dirs:
                continue
            directory = destination / relative
            if directory.is_dir() and not any(directory.iterdir()):
                directory.rmdir()
        for relative, path in source_files.items():
            if hash_tree_one(destination / relative) != hash_tree_one(path):
                raise SyncIOError(f"verification failed for {relative}")
    except Exception as exc:
        try:
            apply_snapshot(backup, destination)
        except Exception as restore_error:
            raise SyncIOError(
                f"{exc}. Restoring the backup also failed: {restore_error}"
            ) from exc
        raise
    prune_history(backup_root, slug, keep)
    return written, backup


def hash_tree_one(path: Path) -> str:
    from .inventory import hash_file

    return hash_file(path)


def seed_folder(
    source: Path,
    destination: Path,
    minimum_free: int,
    source_is_icloud: bool = False,
) -> list[str]:
    """Create ``destination`` as a full copy of ``source``.

    Nothing was there before, so a failure removes the new folder again.
    """
    if destination.exists():
        raise SyncIOError(f"{destination.name} already exists and was left alone")
    source_files = files_to_transfer(source, icloud=source_is_icloud)
    needed = sum(path.stat().st_size for path in source_files.values())
    if free_bytes(destination.parent) < needed + minimum_free:
        raise SyncIOError(
            f"Not enough free disk space to copy {source.name}."
        )
    written: list[str] = []
    destination.mkdir(parents=True)
    try:
        (destination / ".lock").touch()
        for relative, path in sorted(source_files.items()):
            copy_verified(path, destination / relative)
            written.append(relative)
        for relative, path in source_files.items():
            if hash_tree_one(destination / relative) != hash_tree_one(path):
                raise SyncIOError(f"verification failed for {relative}")
    except Exception:
        import shutil

        shutil.rmtree(destination, ignore_errors=True)
        raise
    return written


def _dir_newest_mtime(path: Path) -> float:
    newest = 0.0
    for file in path.rglob("*"):
        if not file.is_file():
            continue
        try:
            newest = max(newest, file.stat().st_mtime)
        except OSError:
            continue
    if newest == 0.0:
        try:
            newest = path.stat().st_mtime
        except OSError:
            newest = 0.0
    return newest


def _dir_fileset(path: Path) -> set[str]:
    return {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}


def normalize_commit_slots(save_dir: Path, logger: Logger | None = None) -> list[str]:
    """If a save has commit folders like 0/1, make the older one a copy of the
    most recent one (write time). Only when both slots look like the same save
    structure (same file set) to avoid touching unrelated per-slot folders.
    """
    try:
        children = [p for p in save_dir.iterdir() if p.is_dir() and p.name in {"0", "1"}]
    except OSError:
        return []
    if len(children) < 2:
        return []
    sets = [_dir_fileset(c) for c in children]
    if not sets[0] or sets[0] != sets[1]:
        return []
    scored = [(_dir_newest_mtime(child), child.name, child) for child in children]
    scored_sorted = sorted(scored, key=lambda x: (x[0], -int(x[1]) if x[1].isdigit() else 0), reverse=True)
    best_mt, best_name, best_dir = scored_sorted[0]
    actions: list[str] = []
    for mt, name, child in scored_sorted[1:]:
        if abs(mt - best_mt) < 1.0:
            continue
        try:
            import shutil
            for src in best_dir.rglob("*"):
                rel = src.relative_to(best_dir)
                dst = child / rel
                if src.is_dir():
                    dst.mkdir(parents=True, exist_ok=True)
                else:
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(src, dst)
            best_rel = {p.relative_to(best_dir).as_posix() for p in best_dir.rglob("*") if p.is_file()}
            for dst in list(child.rglob("*")):
                if dst.is_file():
                    rel = dst.relative_to(child).as_posix()
                    if rel not in best_rel:
                        try:
                            dst.unlink()
                        except OSError:
                            pass
            msg = f"normalized slot {name} <- {best_name} (most recent write time)"
            actions.append(msg)
            if logger:
                logger.log(f"{save_dir.name}: {msg}")
        except OSError:
            continue
    return actions


def execute_plan(
    pair: PairedSave,
    plan: Plan,
    state: SyncState,
    backup_root: Path,
    keep: int,
    minimum_free: int,
    logger: Logger,
    write: bool,
) -> Plan:
    """Apply a plan. When ``write`` is false, only the decision is logged."""
    if plan.action in {"unchanged", "keep_local", "icloud_ahead", "one_sided", "unavailable", "skipped"}:
        logger.log(f"{plan.game_name}: {plan.detail}")
        return plan

    if plan.action == "create":
        logger.log(f"{plan.game_name}: {plan.detail}")
        source = pair.icloud.path if pair.icloud is not None else pair.ryujinx.path
        assert source is not None
        destination = Path(plan.new_save_path)
        if not write:
            logger.log(f"{plan.game_name}: dry run, no files copied.")
            for relative in sorted(files_to_transfer(source, icloud=pair.icloud is not None and source == pair.icloud.path)):
                logger.log(f"{plan.game_name}: would copy {relative}.")
            return plan
        try:
            written = seed_folder(
                source,
                destination,
                minimum_free,
                source_is_icloud=pair.icloud is not None and source == pair.icloud.path,
            )
        except (SyncIOError, OSError) as exc:
            logger.log(
                f"{plan.game_name}: could not create {destination.name} and nothing was changed. {exc}"
            )
            return Plan(
                identity_key=plan.identity_key,
                game_name=plan.game_name,
                action="unavailable",
                detail=str(exc),
                icloud_save_id=plan.icloud_save_id,
                ryujinx_save_id=plan.ryujinx_save_id,
            )
        created_icloud = pair.icloud is None
        icloud_path = destination if created_icloud else pair.icloud.path
        ryujinx_path = pair.ryujinx.path if created_icloud else destination
        icloud_hashes = hash_tree(content_files(icloud_path, icloud=True))
        ryujinx_hashes = hash_tree(content_files(ryujinx_path))
        created = Plan(
            identity_key=plan.identity_key,
            game_name=plan.game_name,
            action=plan.action,
            detail=plan.detail,
            icloud_save_id=plan.new_save_id if created_icloud else plan.icloud_save_id,
            ryujinx_save_id=plan.ryujinx_save_id if created_icloud else plan.new_save_id,
            icloud_files=icloud_hashes,
            ryujinx_files=ryujinx_hashes,
        )
        _record(
            state,
            created,
            status="ok",
            direction="ryujinx_to_icloud" if created_icloud else "icloud_to_ryujinx",
        )
        logger.log(
            f"{plan.game_name}: SHA-256 verification successful for {len(written)} file(s). "
            "Synchronization completed."
        )
        for relative in written:
            logger.log(f"{plan.game_name}: copied {relative}.")
        return created

    if plan.action == "conflict":
        logger.log(f"{plan.game_name}: {plan.detail}")
        existing = state.saves.get(plan.identity_key)
        already_recorded = (
            existing is not None
            and existing.status == "conflict"
            and existing.icloud_files == plan.icloud_files
            and existing.ryujinx_files == plan.ryujinx_files
        )
        if write and plan.icloud_files is not None and not already_recorded:
            _record(state, plan, status="conflict", direction="none")
            logger.log(f"{plan.game_name}: conflict recorded. Neither save was overwritten.")
        return plan

    if plan.action == "establish_baseline":
        logger.log(f"{plan.game_name}: {plan.detail}")
        if write:
            _record(state, plan, status="baselined", direction="none")
            logger.log(f"{plan.game_name}: baseline recorded.")
        return plan

    if plan.action not in {"pull", "push"}:
        logger.log(f"{plan.game_name}: {plan.detail}")
        return plan

    assert pair.icloud is not None and pair.ryujinx is not None
    if plan.action == "pull":
        source, destination, direction = pair.icloud.path, pair.ryujinx.path, "icloud_to_ryujinx"
        logger.log(
            f"{plan.game_name}: preparing Ryujinx save {pair.ryujinx.save_id} "
            f"from iCloud save {pair.icloud.save_id}."
        )
    else:
        source, destination, direction = pair.ryujinx.path, pair.icloud.path, "ryujinx_to_icloud"
        logger.log(
            f"{plan.game_name}: preparing MelonX save {pair.icloud.save_id} "
            f"from Ryujinx save {pair.ryujinx.save_id}."
        )

    source_is_icloud = plan.action == "pull"
    planned = sorted(files_to_transfer(source, icloud=source_is_icloud))
    if not write:
        logger.log(f"{plan.game_name}: dry run, no files copied.")
        for relative in planned:
            logger.log(f"{plan.game_name}: would copy {relative}.")
        return plan

    slug = _slug(plan.game_name, pair.identity.title_id)
    try:
        written, backup = transfer(
            source,
            destination,
            backup_root,
            slug,
            keep,
            minimum_free,
            source_is_icloud=source_is_icloud,
        )
    except (SyncIOError, OSError) as exc:
        logger.log(f"{plan.game_name}: synchronization failed and the previous save was kept. {exc}")
        return Plan(
            identity_key=plan.identity_key,
            game_name=plan.game_name,
            action="unavailable",
            detail=str(exc),
            icloud_save_id=plan.icloud_save_id,
            ryujinx_save_id=plan.ryujinx_save_id,
        )

    # Identical content (and no conflict-copy cleanup needed): nothing to copy.
    if not written and backup is None:
        icloud_hashes = hash_tree(content_files(pair.icloud.path, icloud=True))
        ryujinx_hashes = hash_tree(content_files(pair.ryujinx.path))
        if icloud_hashes == ryujinx_hashes:
            updated = Plan(
                identity_key=plan.identity_key,
                game_name=plan.game_name,
                action="unchanged",
                detail=plan.detail + " Files are already identical; nothing was copied.",
                icloud_save_id=plan.icloud_save_id,
                ryujinx_save_id=plan.ryujinx_save_id,
                icloud_files=icloud_hashes,
                ryujinx_files=ryujinx_hashes,
            )
            _record(state, updated, status="ok", direction=direction)
            logger.log(f"{plan.game_name}: files already identical, nothing copied.")
            return updated

    # Normalize 0/1 commit slots by most recent write time on both sides.
    if write:
        normalize_commit_slots(source, logger)
        normalize_commit_slots(destination, logger)

    icloud_hashes = hash_tree(content_files(pair.icloud.path, icloud=True))
    ryujinx_hashes = hash_tree(content_files(pair.ryujinx.path))
    if icloud_hashes != ryujinx_hashes:
        logger.log(f"{plan.game_name}: copies differ after transfer. Check the backup.")
        return plan
    updated = Plan(
        identity_key=plan.identity_key,
        game_name=plan.game_name,
        action=plan.action,
        detail=plan.detail,
        icloud_save_id=plan.icloud_save_id,
        ryujinx_save_id=plan.ryujinx_save_id,
        icloud_files=icloud_hashes,
        ryujinx_files=ryujinx_hashes,
    )
    _record(state, updated, status="ok", direction=direction)
    logger.log(f"{plan.game_name}: backup created at {backup}.")
    logger.log(
        f"{plan.game_name}: SHA-256 verification successful for {len(written)} file(s). "
        "Synchronization completed."
    )
    for relative in written:
        logger.log(f"{plan.game_name}: copied {relative}.")
    return updated
