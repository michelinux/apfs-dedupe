#!/usr/bin/env python3
"""apfs-dedupe prefilter: keep fclones from re-reading files that are already clones.

A re-run of apfs-dedupe over a tree it has already deduped finds the same
duplicate groups as the first run, and fclones hashes every byte of every one of
them again before the apply recognizes the clones and leaves them alone. This
walk runs first and takes those files out of fclones' input.

It lists the scope with getattrlistbulk(2), which returns a whole directory's
metadata in a few calls and never reads file data, and asks APFS for each file's
clone id (ATTR_CMNEXT_CLONEID) and clone count (ATTR_CMNEXT_CLONE_REFCNT). The
clone id names the data stream a file reads its extents from. clonefile(2) gives
the clone the source's data stream, and the first change to either file -- a
write, a write through a mapping once it reaches the file, a truncate, an
extend, a punched hole -- moves the changed file to a new one. So two regular
files of the same size with the same clone id on the same device read the same
extents: their bytes are equal without reading them. getattrlist(2) documents
the id as the way to find "files that are pure clones of each other", and
test/test_prefilter.py checks each of those changes against the volume it runs on.

ATTR_CMNEXT_PRIVATESIZE is not used: it counts bytes a snapshot still holds as
shared, so a file can report no private bytes and still differ from every other
file on the volume.

For each set of such files only the first is given to fclones, which hashes it as
before. The rest are withheld and written to the --shared-out report, and the
apply engine adds them back to that file's group (or makes them a group of their
own), where its own full extent-map check and, before any change, its byte
compare still run on every one of them. A file whose sharing is not proven this
way is always given to fclones:

  - it has no clone of the same size in the scope (refcount below 2, or the
    others are outside the scope or excluded);
  - it is hard-linked, compressed (decmpfs keeps the bytes outside the data
    stream), dataless, or below --min;
  - its path might match an --exclude pattern (see _MightExclude).

fclones still applies every filter itself: it reads the same --exclude, --min,
--one-fs, --hidden and --no-ignore options on its --stdin input. This walk only
decides which paths to offer it. A directory the walk cannot list, or lists but
cannot describe safely on stdin (a name with a newline, a name that is not
UTF-8), is offered to fclones as a directory, which fclones walks itself, so its
errors and its results are what they were without the prefilter.

Output: fclones' input on stdout, one path per line, and the withheld sets as
JSON in --shared-out. When nothing is withheld stdout is empty and the wrapper
runs the plain fclones walk. Exit status 3 (the reason on stderr) means the
prefilter cannot run with these arguments and the wrapper should do the same.

macOS / APFS only. See docs/architecture.md "Re-runs: hashing only what changed".
"""

import argparse
import ctypes
import ctypes.util
import errno
import fnmatch
import json
import os
import queue
import re
import struct
import sys
import threading
from collections.abc import Callable, Iterator, Sequence
from typing import IO, NamedTuple, cast

# The apply engine sits beside this file; import it from there whatever the
# interpreter's path (python3 -I leaves the script's directory off it).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from apply import inspect_workers

FALLBACK = 3

# <sys/attr.h>
ATTR_BIT_MAP_COUNT = 5
ATTR_CMN_NAME = 0x00000001
ATTR_CMN_DEVID = 0x00000002
ATTR_CMN_OBJTYPE = 0x00000008
ATTR_CMN_FLAGS = 0x00040000
ATTR_CMN_FILEID = 0x02000000
ATTR_CMN_ERROR = 0x20000000
ATTR_CMN_RETURNED_ATTRS = 0x80000000
ATTR_DIR_MOUNTSTATUS = 0x00000004
DIR_MNTSTATUS_MNTPOINT = 0x00000001
ATTR_FILE_LINKCOUNT = 0x00000001
ATTR_FILE_DATALENGTH = 0x00000200
ATTR_CMNEXT_CLONEID = 0x00000100
ATTR_CMNEXT_CLONE_REFCNT = 0x00001000
FSOPT_PACK_INVAL_ATTRS = 0x00000008
FSOPT_ATTR_CMN_EXTENDED = 0x00000020
# <sys/vnode.h> enum vtype
VREG = 1
VDIR = 2
# <sys/stat.h>
UF_COMPRESSED = 0x00000020
SF_DATALESS = 0x40000000
# <sys/fcntl.h>
O_NOFOLLOW_ANY = 0x20000000
# <sys/syslimits.h> PATH_MAX for realpath(3)
_MAXPATHLEN = 1024

BULK_BUFFER = 256 * 1024

_COMMON = (
    ATTR_CMN_RETURNED_ATTRS
    | ATTR_CMN_ERROR
    | ATTR_CMN_NAME
    | ATTR_CMN_DEVID
    | ATTR_CMN_OBJTYPE
    | ATTR_CMN_FLAGS
    | ATTR_CMN_FILEID
)
_DIR = ATTR_DIR_MOUNTSTATUS
_FILE = ATTR_FILE_LINKCOUNT | ATTR_FILE_DATALENGTH
_EXT = ATTR_CMNEXT_CLONEID | ATTR_CMNEXT_CLONE_REFCNT


class _AttrList(ctypes.Structure):
    _fields_ = [
        ("bitmapcount", ctypes.c_ushort),
        ("reserved", ctypes.c_uint16),
        ("commonattr", ctypes.c_uint32),
        ("volattr", ctypes.c_uint32),
        ("dirattr", ctypes.c_uint32),
        ("fileattr", ctypes.c_uint32),
        ("forkattr", ctypes.c_uint32),
    ]


_lib = ctypes.CDLL(ctypes.util.find_library("System"), use_errno=True)
# int getattrlistbulk(int dirfd, struct attrlist *, void *buf, size_t, uint64_t options)
_lib.getattrlistbulk.argtypes = (
    ctypes.c_int,
    ctypes.c_void_p,
    ctypes.c_void_p,
    ctypes.c_size_t,
    ctypes.c_uint64,
)
_lib.getattrlistbulk.restype = ctypes.c_int
# char *realpath(const char *file_name, char *resolved_name)
_lib.realpath.argtypes = (ctypes.c_char_p, ctypes.c_void_p)
_lib.realpath.restype = ctypes.c_char_p

# With FSOPT_PACK_INVAL_ATTRS every requested attribute of the groups that apply
# to an entry is packed, zero-filled where the volume has no value, so a file
# record and a directory record each have one fixed layout: a file carries no
# directory attributes and a directory no file attributes. The returned attribute
# set says which values are real. Each attribute is 4-byte aligned, in bit order
# within its group, with ATTR_CMN_ERROR first. Decoding is where the walk spends
# its time, so it is two unpacks per entry.
_HEAD = struct.Struct(
    "=I"  # record length
    "5I"  # attribute_set_t returned: common, vol, dir, file, extended
    "I"  # ATTR_CMN_ERROR
    "iI"  # ATTR_CMN_NAME: attrreference_t (offset from itself, length)
    "i"  # ATTR_CMN_DEVID
    "I"  # ATTR_CMN_OBJTYPE
    "I"  # ATTR_CMN_FLAGS
    "Q"
)  # ATTR_CMN_FILEID
_FILE_TAIL = struct.Struct(
    "=I"  # ATTR_FILE_LINKCOUNT
    "q"  # ATTR_FILE_DATALENGTH
    "Q"  # ATTR_CMNEXT_CLONEID
    "I"
)  # ATTR_CMNEXT_CLONE_REFCNT
_DIR_TAIL = struct.Struct(
    "=I"  # ATTR_DIR_MOUNTSTATUS
    "Q"  # ATTR_CMNEXT_CLONEID
    "I"
)  # ATTR_CMNEXT_CLONE_REFCNT
_NAME_REF = 4 + 20 + 4
_LENGTH = struct.Struct("=I")


class Entry(NamedTuple):
    """One directory entry as getattrlistbulk described it. objtype is None when
    the kernel reported an error for the entry instead of its attributes, and
    clone_id / clone_refcnt are None where the volume does not report them."""

    name: bytes
    objtype: int | None
    dev: int
    ino: int
    flags: int
    mounted_on: bool
    nlink: int
    size: int
    clone_id: int | None
    clone_refcnt: int | None


def _parse_entry(buf: memoryview, base: int) -> Entry:
    (
        length,
        common,
        _vol,
        dirs,
        files,
        ext,
        err,
        name_off,
        name_len,
        dev,
        objtype,
        flags,
        fileid,
    ) = _HEAD.unpack_from(buf, base)
    start = base + _NAME_REF + name_off
    name = bytes(buf[start : start + name_len]).split(b"\0", 1)[0]
    known = bool(common & ATTR_CMN_OBJTYPE) and not (common & ATTR_CMN_ERROR and err)
    mounted_on, nlink, size = False, 0, -1
    clone_id: int | None = None
    clone_refcnt: int | None = None
    if files and _HEAD.size + _FILE_TAIL.size <= length:
        nlink, size, cid, refcnt = _FILE_TAIL.unpack_from(buf, base + _HEAD.size)
        if not files & ATTR_FILE_LINKCOUNT:
            nlink = 0
        if not files & ATTR_FILE_DATALENGTH:
            size = -1
    elif dirs and _HEAD.size + _DIR_TAIL.size <= length:
        mstatus, cid, refcnt = _DIR_TAIL.unpack_from(buf, base + _HEAD.size)
        mounted_on = bool(
            dirs & ATTR_DIR_MOUNTSTATUS and mstatus & DIR_MNTSTATUS_MNTPOINT
        )
    else:
        return Entry(name, None, dev, fileid, flags, False, 0, -1, None, None)
    if ext & ATTR_CMNEXT_CLONEID:
        clone_id = cid
    if ext & ATTR_CMNEXT_CLONE_REFCNT:
        clone_refcnt = refcnt
    return Entry(
        name,
        objtype if known else None,
        dev,
        fileid,
        flags,
        mounted_on,
        nlink,
        size,
        clone_id,
        clone_refcnt,
    )


_ATTRS = _AttrList(ATTR_BIT_MAP_COUNT, 0, _COMMON, 0, _DIR, _FILE, _EXT)
# One buffer per thread for the whole walk, read through a memoryview: allocating
# or copying 256 KiB per directory costs more than listing a small one.
_local = threading.local()


def _buffer() -> "tuple[ctypes.Array[ctypes.c_char], memoryview]":
    try:
        return cast("tuple[ctypes.Array[ctypes.c_char], memoryview]", _local.buf)
    except AttributeError:
        buf = ctypes.create_string_buffer(BULK_BUFFER)
        pair = (buf, memoryview(buf).cast("B"))
        _local.buf = pair
        return pair


def list_dir(path: str) -> list[Entry]:
    """Every entry of the directory at path, described by getattrlistbulk. Raises
    OSError if the directory cannot be opened or read. O_NOFOLLOW: the walk never
    follows a symlink, as fclones does not."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW | os.O_CLOEXEC)
    try:
        al = _ATTRS
        buf, view = _buffer()
        entries: list[Entry] = []
        while True:
            n = _lib.getattrlistbulk(
                fd,
                ctypes.byref(al),
                buf,
                BULK_BUFFER,
                FSOPT_ATTR_CMN_EXTENDED | FSOPT_PACK_INVAL_ATTRS,
            )
            if n < 0:
                e = ctypes.get_errno()
                raise OSError(e, os.strerror(e), path)
            if n == 0:
                return entries
            raw = view
            base = 0
            for _ in range(n):
                (length,) = _LENGTH.unpack_from(raw, base)
                if length < _HEAD.size:
                    raise OSError(errno.EBADMSG, "short getattrlistbulk record", path)
                entries.append(_parse_entry(raw, base))
                base += length
    finally:
        os.close(fd)


# ---- --exclude patterns ----------------------------------------------------
# fclones matches each --exclude glob against the absolute path, with ** as any
# characters, * and ? as any but '/', and a relative glob anchored at its working
# directory; on --stdin input it also drops a file whose path plus '/' a pattern
# matches as a prefix. Rather than re-implement that exactly, the walk uses two
# deliberately one-sided approximations, so a mismatch can only cost speed:
#
#   _Prune      SUBSET:   a directory it prunes, fclones would skip too. Pruning
#                         less than fclones only means offering it paths it drops.
#   _MightExclude SUPERSET: every path fclones could exclude, and more. A file it
#                         flags is never withheld, so a withheld file is one
#                         fclones would have kept; flagging more only means
#                         hashing a file the prefilter could have skipped.

_SEGMENT_SAFE = re.compile(r"[^*?\[\]{}\\/]*(?:[*?][^*?\[\]{}\\/]*)*")


class _Prune:
    """Patterns of the one shape that names whole directories: **/a/b/** where each
    segment is a literal or uses only * and ?, matched within one component (the
    narrower reading, so the result stays a subset of what fclones excludes)."""

    def __init__(self, patterns: Sequence[str]) -> None:
        self.rules: list[tuple[str, ...]] = []
        for p in patterns:
            if not (p.startswith("**/") and p.endswith("/**")):
                continue
            segs = tuple(p[3:-3].split("/"))
            if segs and all(
                s and s != "**" and _SEGMENT_SAFE.fullmatch(s) for s in segs
            ):
                self.rules.append(segs)

    def matches_any(self, path: str) -> bool:
        """True if path itself or any of its ancestors matches a prune rule."""
        if not self.rules:
            return False
        parts = [c for c in path.split("/") if c]
        return any(_prune_rule_matches_path(segs, parts) for segs in self.rules)

    def matches(self, path: str) -> bool:
        if not self.rules:
            return False
        parts = path.split("/")
        for segs in self.rules:
            n = len(segs)
            if len(parts) > n and all(
                fnmatch.fnmatchcase(parts[-n + i], segs[i]) for i in range(n)
            ):
                return True
        return False


def _literal_chunks(glob: str) -> list[str]:
    """The glob's literal text, split at each wildcard construct ([...], {...}, *,
    ?, an escape). Any string the glob matches, under any reading of those
    constructs and any anchoring, contains these chunks in this order."""
    chunks: list[str] = []
    cur: list[str] = []
    i = 0
    while i < len(glob):
        c = glob[i]
        if c in "\\*?[{":
            chunks.append("".join(cur))
            cur = []
            if c == "\\":
                i += 2
            elif c in "[{":
                j = glob.find("]" if c == "[" else "}", i + 1)
                i = len(glob) if j < 0 else j + 1
            else:
                i += 1
        else:
            cur.append(c)
            i += 1
    chunks.append("".join(cur))
    return [c for c in chunks if c]


class _MightExclude:
    """True for any path an --exclude might drop: one that contains each pattern's
    literal chunks in order. That ignores where a wildcard may match and where a
    pattern is anchored, so it covers fclones' rules whatever their details, and
    it is linear in the path, unlike a regex with a leading .* per pattern. The
    path is tried with a '/' appended too, for fclones' prefix test on --stdin
    input."""

    def __init__(self, patterns: Sequence[str]) -> None:
        self.patterns = [_literal_chunks(p) for p in patterns]

    @staticmethod
    def _contains_in_order(text: str, chunks: Sequence[str]) -> bool:
        at = 0
        for chunk in chunks:
            at = text.find(chunk, at)
            if at < 0:
                return False
            at += len(chunk)
        return True

    def matches(self, path: str) -> bool:
        probe = path + "/"
        return any(self._contains_in_order(probe, chunks) for chunks in self.patterns)


# ---- --min --------------------------------------------------------------------
_UNITS = {
    "": 1,
    "b": 1,
    "k": 1024,
    "kb": 1000,
    "kib": 1024,
    "m": 1024**2,
    "mb": 1000**2,
    "mib": 1024**2,
    "g": 1024**3,
    "gb": 1000**3,
    "gib": 1024**3,
    "t": 1024**4,
    "tb": 1000**4,
    "tib": 1024**4,
}


def parse_min(text: str) -> int | None:
    """--min as a byte count no smaller than fclones' reading of it, or None if it
    does not parse. Each single-letter unit takes its binary value, the larger of
    the two readings, so a size this admits is one fclones admits too."""
    m = re.fullmatch(r"\s*(\d+)\s*([A-Za-z]*)\s*", text)
    if not m:
        return None
    unit = _UNITS.get(m.group(2).lower())
    if unit is None:
        return None
    return int(m.group(1)) * unit


# ---- the walk -----------------------------------------------------------------
def _describable(name: bytes) -> str | None:
    """The name as fclones can read it back from a line of stdin, or None: it
    reads UTF-8 lines and strips a trailing CR."""
    if b"\n" in name or b"\r" in name:
        return None
    try:
        return name.decode("utf-8")
    except UnicodeDecodeError:
        return None


class _Listed(NamedTuple):
    """What the walk keeps of a listed directory to offer it to fclones later:
    the names to offer one by one if it has to be split, and its subdirectories
    (pruned and other-volume ones left out)."""

    offer: list[str]
    subdirs: list[str]


type _DirId = tuple[int, int]


def _fclones_order(path: str) -> tuple[int, list[str]]:
    """Where fclones lists a path within a group. Its Path orders by parent
    before name, so a shallower path sorts first and paths of one depth compare
    component by component."""
    parts = path.split("/")
    return len(parts), parts


def _prune_rule_matches_path(segs: tuple[str, ...], parts: list[str]) -> bool:
    """True if segs appears as consecutive path components anywhere in parts."""
    n = len(segs)
    for i in range(len(parts) - n + 1):
        if all(fnmatch.fnmatchcase(parts[i + j], segs[j]) for j in range(n)):
            return True
    return False


def _aliases_may_differ_under_excludes(
    p1: str, p2: str, excludes: Sequence[str], prune: _Prune
) -> bool:
    """True if an --exclude pattern could match paths under p1 differently from
    paths under p2. Conservative: returns True for any exclude outside _Prune's
    **/a/b/** form, or when a _Prune rule matches p1 and p2 (or their trailing
    boundary prefixes) differently."""
    if p1 == p2 or not excludes:
        return False
    if len(prune.rules) != len(excludes):
        return True
    parts1 = [c for c in p1.split("/") if c]
    parts2 = [c for c in p2.split("/") if c]
    for segs in prune.rules:
        # _Prune accepts a segment like "a**b" as one component, but fclones
        # lets an embedded "**" cross "/"; treat that as ambiguous.
        if any("**" in seg for seg in segs):
            return True
        if _prune_rule_matches_path(segs, parts1) != _prune_rule_matches_path(
            segs, parts2
        ):
            return True
        for k in range(1, len(segs)):
            m1 = len(parts1) >= k and all(
                fnmatch.fnmatchcase(parts1[-k + j], segs[j]) for j in range(k)
            )
            m2 = len(parts2) >= k and all(
                fnmatch.fnmatchcase(parts2[-k + j], segs[j]) for j in range(k)
            )
            if m1 != m2:
                return True
    return False


_DATA_PREFIX = "/System/Volumes/Data"


def _fclones_spelling(path: str) -> str | None:
    """Path resolved via libc realpath(3), matching fclones' canonicalization:
    on-disk case (including APFS Unicode case-folding), /System/Volumes/Data
    preserved on the Data volume, and separate volume mounts resolved to
    /Volumes/.... Refuses any path containing a symlink component
    (O_NOFOLLOW_ANY) and verifies both endpoints still name the same directory
    so neither an ancestor symlink nor a concurrent rename can redirect the
    walk outside the requested scope."""
    try:
        orig_fd = os.open(
            path, os.O_RDONLY | os.O_DIRECTORY | O_NOFOLLOW_ANY | os.O_CLOEXEC
        )
    except OSError:
        return None
    try:
        orig_st = os.fstat(orig_fd)
    finally:
        os.close(orig_fd)
    buf = ctypes.create_string_buffer(_MAXPATHLEN)
    raw = _lib.realpath(os.fsencode(path), buf)
    if not raw:
        return None
    real = _describable(raw)
    if real is None:
        return None
    try:
        real_fd = os.open(
            real, os.O_RDONLY | os.O_DIRECTORY | O_NOFOLLOW_ANY | os.O_CLOEXEC
        )
    except OSError:
        return None
    try:
        if not os.path.samestat(orig_st, os.fstat(real_fd)):
            return None
    finally:
        os.close(real_fd)
    return real


def _firmlink_aliases(abspath: str) -> list[str]:
    """abspath plus its /System/Volumes/Data counterpart (in either direction)
    when both name the same directory."""
    aliases = [abspath]
    if abspath.startswith(_DATA_PREFIX + "/"):
        other = abspath[len(_DATA_PREFIX) :] or "/"
    elif abspath != _DATA_PREFIX:
        other = _DATA_PREFIX + abspath
    else:
        return aliases
    try:
        if os.path.samestat(os.lstat(abspath), os.lstat(other)):
            aliases.append(other)
    except OSError:
        pass
    return aliases


def _dedupe_scopes(
    scopes: str | Sequence[str], excludes: Sequence[str], prune: _Prune
) -> tuple[list[tuple[str, _DirId]], bool]:
    """Collapse scopes that name the same directory (same device and inode),
    including case-insensitive and firmlink aliases, keeping the spelling that
    sorts first under _fclones_order so the canonical matches a plain scan.
    Each kept scope is normalized to its on-disk case (_fclones_spelling) so
    shared-report representatives match the paths fclones emits for
    merge_shared(). Returns (kept, incomplete); incomplete is True if two
    distinct spellings of one directory may differ under --exclude, so
    collapsing or withholding could disagree with fclones. Nested scopes are
    kept here and resolved during the walk, so a descendant behind an
    unlistable intermediate directory is not dropped."""
    raw = [scopes] if isinstance(scopes, str) else list(scopes)
    seen: dict[_DirId, int] = {}
    kept: list[tuple[str, _DirId]] = []
    incomplete = False
    for s in raw:
        norm = s.rstrip("/") or "/"
        st = os.lstat(norm)
        key = (st.st_dev, st.st_ino)
        real = _fclones_spelling(norm)
        if real is None:
            if excludes:
                incomplete = True
            spelling = norm
        else:
            spelling = real
            try:
                rst = os.lstat(spelling)
                if (rst.st_dev, rst.st_ino) != key:
                    incomplete = True
            except OSError:
                incomplete = True
        idx = seen.get(key)
        if idx is not None:
            prev = kept[idx][0]
            try:
                if not os.path.samestat(os.lstat(prev), os.lstat(spelling)):
                    incomplete = True
            except OSError:
                incomplete = True
            if _aliases_may_differ_under_excludes(prev, spelling, excludes, prune):
                incomplete = True
            if _fclones_order(spelling) < _fclones_order(prev):
                kept[idx] = (spelling, key)
            continue
        seen[key] = len(kept)
        kept.append((spelling, key))
    return kept, incomplete


def _dir_ancestors(path: str, scope_dev: int) -> set[_DirId]:
    """(dev, ino) of every ancestor directory of path on scope_dev, excluding
    path itself. Uses stat on ancestors so symlinks above a scope (such as
    /tmp -> /private/tmp) resolve to the real directory identity, and also
    walks the /System/Volumes/Data alias (in either direction) when it names
    the same directory so firmlinked scopes see their backing ancestors."""
    ancestors: set[_DirId] = set()
    abspath = os.path.abspath(path)
    try:
        self_st = os.lstat(abspath)
        self_id: _DirId | None = (self_st.st_dev, self_st.st_ino)
    except OSError:
        self_id = None
    for start in _firmlink_aliases(abspath):
        cur = os.path.dirname(start)
        while cur and cur != start:
            try:
                st = os.stat(cur)
            except OSError:
                break
            if st.st_dev == scope_dev:
                ancestors.add((st.st_dev, st.st_ino))
            parent = os.path.dirname(cur)
            if parent == cur:
                break
            cur = parent
    if self_id is not None:
        ancestors.discard(self_id)
    return ancestors


class Walk:
    """The scopes' files split into fclones' input and the withheld clone sets.

    Two passes. The first lists every directory and records the clone candidates.
    The second offers fclones as few paths as it can: a directory whose subtree
    holds no withheld file goes as the directory, which fclones walks itself (its
    own walk is parallel and does one stat per entry, while each path read from
    stdin costs it two, serially); only the directories on the way to a withheld
    file are split into their files and subdirectories."""

    def __init__(
        self, scopes: str | Sequence[str], min_size: int, excludes: Sequence[str]
    ) -> None:
        self._excludes = list(excludes)
        self.min_size = max(1, min_size)
        self.prune = _Prune(self._excludes)
        self.might_exclude = _MightExclude(self._excludes)
        self._input_scopes, self.incomplete = _dedupe_scopes(
            scopes, self._excludes, self.prune
        )
        self.scopes = [s for s, _id in self._input_scopes]
        self.scope_dev = self._input_scopes[0][1][0]
        # (dev, clone id, size) -> {inode: path} of the files sharing that stream;
        # keying by inode ensures one file is recorded at most once.
        self.clones: dict[tuple[int, int, int], dict[int, str]] = {}
        self.listed: dict[str, _Listed] = {}
        self.opaque_dirs: set[_DirId] = set()

    def _candidate(self, path: str, e: Entry) -> bool:
        return (
            e.clone_id is not None
            and e.clone_id != 0
            and e.clone_refcnt is not None
            and e.clone_refcnt >= 2
            and e.nlink == 1
            and e.size >= self.min_size
            and not e.flags & (UF_COMPRESSED | SF_DATALESS)
            and not self.might_exclude.matches(path)
        )

    def run(self, out: Callable[[str], None], workers: int = 1) -> None:
        """Offer fclones its input through out, holding back the clone sets for
        sets()."""
        self._list_all(workers)
        if self.incomplete:
            self.clones.clear()
            return
        withheld = {p for _size, files in self.sets() for p in files[1:]}
        scope_set = set(self.scopes)
        split: set[str] = set()
        for p in withheld:
            d = os.path.dirname(p)
            while d not in split:
                split.add(d)
                if d in scope_set:
                    break
                parent = os.path.dirname(d)
                if parent == d:
                    break
                d = parent
        offered_clones = {
            p for files in self.clones.values() for p in files.values()
        } - withheld
        stack: list[str] = []
        for scope in self.scopes:
            if scope not in split:
                out(scope)  # nothing withheld: fclones walks the whole scope
            else:
                stack.append(scope)
        while stack:
            d = stack.pop()
            listed = self.listed[d]
            prefix = d if d.endswith("/") else d + "/"
            for name in listed.offer:
                out(prefix + name)
            for name in listed.subdirs:
                sub = prefix + name
                if sub in split:
                    stack.append(sub)
                else:
                    out(sub)  # holds nothing withheld: fclones walks it
        for p in sorted(offered_clones):
            if os.path.dirname(p) in split:
                out(p)  # elsewhere it is under a directory already offered

    def _list_all(self, workers: int) -> None:
        """List every directory under the scopes into self.listed and self.clones.
        Directories are listed on worker threads, since listing waits on the disk
        and getattrlistbulk releases the GIL; the bookkeeping stays on this thread.
        Plain queues rather than futures: waiting on a set of futures rescans the
        whole set, which is quadratic over a tree's directories.

        Scopes are walked in ancestor-first waves (by device and inode) so a
        nested scope reached by its ancestor's walk is dropped, while one behind
        an unlistable intermediate directory is kept as its own root."""
        if self.incomplete:
            return
        ancestors = {
            dir_id: _dir_ancestors(path, self.scope_dev)
            for path, dir_id in self._input_scopes
        }
        scope_ids = {dir_id for _p, dir_id in self._input_scopes}
        deps = {dir_id: anc & scope_ids for dir_id, anc in ancestors.items()}

        todo: queue.SimpleQueue[tuple[str, _DirId] | None] = queue.SimpleQueue()
        done: queue.SimpleQueue[tuple[str, _DirId, list[Entry] | OSError]] = (
            queue.SimpleQueue()
        )

        def lister() -> None:
            while True:
                item = todo.get()
                if item is None:
                    return
                d, d_id = item
                try:
                    done.put((d, d_id, list_dir(d)))
                except OSError as e:
                    done.put((d, d_id, e))

        threads = [
            threading.Thread(target=lister, daemon=True) for _ in range(max(1, workers))
        ]
        for t in threads:
            t.start()
        try:
            remaining = list(self._input_scopes)
            active_roots: list[str] = []
            # Only track visited directory identities when multiple scopes can
            # overlap; a single-scope walk has no sibling or nested scope to
            # reconcile and avoids keeping a second index of every directory.
            seen_dirs: dict[_DirId, str] | None = (
                {} if len(self._input_scopes) > 1 else None
            )
            while remaining:
                remaining_ids = {dir_id for _p, dir_id in remaining}
                ready = [
                    (p, dir_id)
                    for p, dir_id in remaining
                    if not (deps[dir_id] & remaining_ids)
                ]
                if not ready:
                    ready = remaining
                ready_ids = {dir_id for _p, dir_id in ready}
                remaining = [
                    (p, dir_id) for p, dir_id in remaining if dir_id not in ready_ids
                ]
                outstanding = 0
                for path, dir_id in ready:
                    if seen_dirs is not None:
                        reached = seen_dirs.get(dir_id)
                        if reached is None:
                            reached = self._find_reached_via_parent(
                                path, dir_id, seen_dirs
                            )
                            if reached is not None:
                                seen_dirs[dir_id] = reached
                        if reached is not None:
                            eff_path = _fclones_spelling(path) or path
                            eff_reached = _fclones_spelling(reached) or reached
                            if _fclones_order(eff_path) < _fclones_order(
                                eff_reached
                            ) or _aliases_may_differ_under_excludes(
                                eff_reached, eff_path, self._excludes, self.prune
                            ):
                                self.incomplete = True
                                return
                            continue
                        # A nested scope inside a pruned --exclude directory was
                        # intentionally skipped by its parent's walk (and fclones
                        # excludes it too); do not reopen it as a new root.
                        if deps[dir_id] and self.prune.matches_any(path):
                            continue
                        # An ancestor (or this scope) was handed whole to
                        # fclones without listing it, so we cannot show whether
                        # fclones will reach this scope on its own; fall back to
                        # the plain scan.
                        if (ancestors[dir_id] | {dir_id}) & self.opaque_dirs:
                            self.incomplete = True
                            return
                        seen_dirs[dir_id] = path
                    active_roots.append(path)
                    todo.put((path, dir_id))
                    outstanding += 1
                while outstanding:
                    d, d_id, listed = done.get()
                    outstanding -= 1
                    for sub_path, sub_id in self._visit(d, d_id, listed, seen_dirs):
                        todo.put((sub_path, sub_id))
                        outstanding += 1
                    if self.incomplete:
                        return
            # Re-check every kept root after all waves finish, in case a strict
            # ancestor queued in the same wave became opaque during listing.
            if seen_dirs is not None and self.opaque_dirs:
                for _path, dir_id in self._input_scopes:
                    if dir_id in seen_dirs and (ancestors[dir_id] & self.opaque_dirs):
                        self.incomplete = True
                        return
            self.scopes = active_roots
        finally:
            for _ in threads:
                todo.put(None)

    def _find_reached_via_parent(
        self, path: str, dir_id: _DirId, seen_dirs: dict[_DirId, str]
    ) -> str | None:
        """If dir_id was reached during an earlier wave under a different
        getattrlistbulk inode (e.g. a firmlink entry whose bulk fileid differs
        from lstat's target inode), find the reached path via its listed parent."""
        for cand in _firmlink_aliases(os.path.abspath(path)):
            parent_dir = os.path.dirname(cand)
            base = os.path.basename(cand)
            if not base or parent_dir == cand:
                continue
            try:
                pst = os.stat(parent_dir)
            except OSError:
                continue
            reached_parent = seen_dirs.get((pst.st_dev, pst.st_ino))
            if reached_parent is None:
                continue
            listed = self.listed.get(reached_parent)
            if listed is None:
                continue
            prefix = (
                reached_parent
                if reached_parent.endswith("/")
                else reached_parent + "/"
            )
            base_cf = base.casefold()
            for name in listed.subdirs:
                if name != base and name.casefold() != base_cf:
                    continue
                sub_path = prefix + name
                try:
                    st = os.lstat(sub_path)
                except OSError:
                    continue
                if (st.st_dev, st.st_ino) == dir_id:
                    return sub_path
        return None

    def _mark_opaque(self, path: str, dir_id: _DirId) -> None:
        """Record a directory as opaque under both its bulk entry id and its
        lstat id, since a firmlink's getattrlistbulk id can differ from the
        target directory id that lstat/stat reports."""
        self.opaque_dirs.add(dir_id)
        try:
            st = os.lstat(path)
        except OSError:
            return
        self.opaque_dirs.add((st.st_dev, st.st_ino))

    def _visit(
        self,
        d: str,
        d_id: _DirId,
        listed: "list[Entry] | OSError",
        seen_dirs: dict[_DirId, str] | None,
    ) -> list[tuple[str, _DirId]]:
        """Record one listed directory; return the subdirectories to list. A
        directory that cannot be listed, or holds a name a line of stdin cannot
        carry, is not recorded: nothing under it is withheld, so it is offered
        whole and fclones lists it (and reports why it cannot)."""
        if isinstance(listed, OSError):
            # Only permission denials establish that fclones cannot list this
            # directory either; any other error (e.g. EBADMSG decoding a bulk
            # record) leaves fclones able to walk through it, so mark it opaque.
            if seen_dirs is not None and listed.errno not in (
                errno.EACCES,
                errno.EPERM,
            ):
                self._mark_opaque(d, d_id)
            return []
        names = [_describable(e.name) for e in listed]
        if any(n is None for n in names):
            if seen_dirs is not None:
                self._mark_opaque(d, d_id)
            return []
        offer: list[str] = []
        subdirs: list[str] = []
        to_list: list[tuple[str, _DirId]] = []
        prefix = d if d.endswith("/") else d + "/"
        for e, name in zip(listed, names, strict=True):
            assert name is not None
            path = prefix + name
            if e.objtype is None:
                # An untyped entry is offered to fclones directly; if it turns
                # out to be a directory above a separately named scope, fclones
                # could walk into it. Mark the entry itself opaque so unrelated
                # siblings do not force a fallback, falling back to the parent
                # only if the entry cannot be stat'd.
                if seen_dirs is not None:
                    if e.ino:
                        self.opaque_dirs.add((e.dev, e.ino))
                    try:
                        st = os.lstat(path)
                        self.opaque_dirs.add((st.st_dev, st.st_ino))
                    except OSError:
                        self._mark_opaque(d, d_id)
                offer.append(name)  # unknown: fclones decides what it is
            elif e.objtype == VDIR:
                if e.mounted_on or e.dev != self.scope_dev:
                    if seen_dirs is not None and e.dev == self.scope_dev:
                        # fclones --one-fs checks st_dev, not mount status, so
                        # it can still traverse a same-device mountpoint; mark
                        # it opaque for any nested scope beneath it.
                        self._mark_opaque(path, (e.dev, e.ino))
                    continue  # --one-fs
                if self.prune.matches(path):
                    continue
                sub_id = (e.dev, e.ino)
                if seen_dirs is not None and sub_id in seen_dirs:
                    # A separately queued root overlapped this walk (e.g. across
                    # a firmlink boundary where lexical parents did not connect
                    # them); fall back rather than risk double-scanning or
                    # offering an unsplit ancestor over a withheld subtree.
                    self.incomplete = True
                    return []
                if e.flags & SF_DATALESS:
                    if seen_dirs is not None:
                        self._mark_opaque(path, sub_id)
                    subdirs.append(name)  # a dataless one is fclones' call, as before
                else:
                    if seen_dirs is not None:
                        seen_dirs[sub_id] = path
                    subdirs.append(name)
                    to_list.append((path, sub_id))
            elif e.objtype == VREG:
                if self._candidate(path, e):
                    assert e.clone_id is not None
                    bucket = self.clones.setdefault((e.dev, e.clone_id, e.size), {})
                    if e.ino in bucket:
                        # The same file was reached through two roots (an
                        # overlap directory identity did not catch); fall back
                        # rather than leave one root unsplit over a withheld
                        # clone.
                        self.incomplete = True
                        return []
                    bucket[e.ino] = path
                else:
                    offer.append(name)
            # symlinks and special files: fclones skips them without -L/-S
        self.listed[d] = _Listed(offer, subdirs)
        return to_list

    _fclones_order = staticmethod(_fclones_order)

    def sets(self) -> Iterator[tuple[int, list[str]]]:
        """(size, files) for each withheld set, in the order fclones lists a group;
        files[0] went to fclones. The apply clones from the first file of a group,
        so offering the member fclones would list first keeps the canonical the
        group would have had with every file hashed, and the plan does not depend
        on the prefilter."""
        for (_dev, _cid, size), files in self.clones.items():
            if len(files) >= 2:
                yield size, sorted(files.values(), key=self._fclones_order)


# Glob syntax fclones accepts and _literal_chunks does not read as it does: an
# extended group, @(a|b) and its ?, *, + and ! forms, whose alternatives would be
# taken for literal text, and a brace group holding a brace, a set or an escape,
# which the search for the first '}' cuts short. Either leaves a chunk no excluded
# path need contain, so a file fclones excludes could be withheld and reach the
# apply. check() refuses these rather than widen the reading.
_UNREAD_GLOB = re.compile(r"[?*+@!]\(|\{[^}]*[{\[\\]")


def check(
    scopes: str | Sequence[str], min_text: str, excludes: Sequence[str]
) -> str | None:
    """Why the prefilter cannot run here, or None if it can."""
    scope_list = [scopes] if isinstance(scopes, str) else list(scopes)
    if not scope_list:
        return "no --scope given"
    if parse_min(min_text) is None:
        return f"cannot read --min {min_text!r}"
    for glob in excludes:
        if _UNREAD_GLOB.search(glob):
            return f"cannot read --exclude {glob!r} the way fclones does"
    devs: set[int] = set()
    for scope in scope_list:
        # Every path offered to fclones starts with a scope, so a scope a line of
        # stdin cannot carry would arrive as other paths, some outside it.
        if _describable(os.fsencode(scope)) is None:
            return f"cannot give fclones the scope {scope!r} on stdin"
        try:
            devs.add(os.lstat(scope).st_dev)
            list_dir(scope)
        except OSError as e:
            return f"cannot list {scope}: {e.strerror}"
    if len(devs) > 1:
        return "scopes are on different volumes"
    return None


def main(argv: Sequence[str] | None = None, stdout: IO[str] = sys.stdout) -> int:
    p = argparse.ArgumentParser(
        description="List fclones' input, withholding proven clones."
    )
    p.add_argument("--scope", action="append", required=True)
    p.add_argument("--min", required=True)
    p.add_argument("--exclude", action="append", default=[])
    p.add_argument("--shared-out", help="where to write the withheld clone sets (JSON)")
    # Listing waits on the disk, so threads overlap the waits; the count is the
    # apply's (one per efficiency core), for the same reason: a scheduled run is a
    # background job macOS keeps on those cores.
    p.add_argument(
        "--workers",
        type=int,
        default=None,
        help="threads listing directories (default: one per efficiency core)",
    )
    args = p.parse_args(argv)
    reason = check(args.scope, args.min, args.exclude)
    if reason is not None:
        print(f"prefilter: {reason}; hashing every file", file=sys.stderr)
        return FALLBACK
    if not args.shared_out:
        p.error("--shared-out is required")
    min_size = parse_min(args.min)
    assert min_size is not None
    walk = Walk(args.scope, min_size, args.exclude)

    offered: list[str] = []
    walk.run(offered.append, args.workers or inspect_workers())
    if walk.incomplete:
        print(
            "prefilter: cannot verify coverage of nested scopes; hashing every file",
            file=sys.stderr,
        )
        return FALLBACK
    sets = list(walk.sets())
    if sets:
        stdout.writelines(p + "\n" for p in offered)
        stdout.flush()
    report = {
        "withheld": sum(len(files) - 1 for _size, files in sets),
        "groups": [{"file_len": size, "files": files} for size, files in sets],
    }
    with open(args.shared_out, "w", encoding="utf-8") as f:
        json.dump(report, f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
