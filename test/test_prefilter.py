#!/usr/bin/env python3
"""The prefilter: which files fclones is spared from hashing, and why that is safe.

The prefilter withholds a file from fclones only when APFS says it reads the same
data stream as another file of the same size. These cases pin that claim to the
volume the suite runs on (every kind of change must move a file off the shared
stream), check the getattrlistbulk decoding against lstat, and check every case
where a file must still be hashed. The --exclude approximations are checked
against real fclones, since fclones is what applies the patterns.

Run by test/test.sh, as the invoking user.
"""

import errno
import json
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "lib"))
import apply as engine
import prefilter

F_PUNCHHOLE = 99
failed = 0


def check(name: str, ok: bool, detail: str = "") -> None:
    global failed
    print(
        f"{'PASS' if ok else 'FAIL'}: prefilter: {name}{' (' + detail + ')' if detail and not ok else ''}"
    )
    failed += 0 if ok else 1


def clone(src: Path, dst: Path) -> None:
    subprocess.run(["cp", "-c", str(src), str(dst)], check=True)


def entry(path: Path) -> prefilter.Entry:
    for e in prefilter.list_dir(str(path.parent)):
        if e.name == path.name.encode():
            return e
    raise FileNotFoundError(path)


def same_stream(a: Path, b: Path) -> bool:
    ea, eb = entry(a), entry(b)
    return ea.clone_id is not None and ea.clone_id == eb.clone_id


def test_clone_id_semantics(root: Path) -> None:
    """The claim the prefilter rests on, on this volume: a clone shares its
    source's clone id, and every way of changing either file gives the changed
    one a new id, so an equal id never hides different bytes."""
    d = root / "semantics"
    d.mkdir()
    a, b = d / "a", d / "b"

    def fresh() -> None:
        for f in (a, b):
            if f.exists():
                f.unlink()
        a.write_bytes(os.urandom(3 << 20))
        clone(a, b)

    fresh()
    ea, eb = entry(a), entry(b)
    check("a clone shares its source's clone id", same_stream(a, b))
    check(
        "a clone's refcount counts both files",
        ea.clone_refcnt is not None
        and ea.clone_refcnt >= 2
        and eb.clone_refcnt == ea.clone_refcnt,
    )
    plain = d / "plain"
    shutil.copyfile(a, plain)
    check("a plain copy has its own clone id", not same_stream(a, plain))
    plain.unlink()

    def rewrite_same(p: Path) -> None:
        with open(p, "r+b") as f:
            f.seek(1 << 20)
            block = f.read(4096)
            f.seek(1 << 20)
            f.write(block)

    def rewrite_other(p: Path) -> None:
        with open(p, "r+b") as f:
            f.seek(4096)
            f.write(os.urandom(4096))

    def append(p: Path) -> None:
        with open(p, "ab") as f:
            f.write(b"x")

    def truncate_and_regrow(p: Path) -> None:
        os.truncate(p, 1 << 20)
        with open(p, "ab") as f:
            f.write(os.urandom(2 << 20))

    def extend_with_hole(p: Path) -> None:
        os.truncate(p, (3 << 20) + 4096)

    def mmap_write(p: Path) -> None:
        fd = os.open(p, os.O_RDWR)
        try:
            with mmap.mmap(fd, 0) as m:
                m[5000] = (m[5000] + 1) % 256
                m.flush()
        finally:
            os.close(fd)

    def punch_hole(p: Path) -> None:
        import fcntl
        import struct

        fd = os.open(p, os.O_RDWR)
        try:
            fcntl.fcntl(fd, F_PUNCHHOLE, struct.pack("=IIqq", 0, 0, 1 << 20, 1 << 20))
        finally:
            os.close(fd)

    changes = [
        ("rewriting a block with the same bytes", rewrite_same),
        ("rewriting a block with other bytes", rewrite_other),
        ("appending", append),
        ("truncating then regrowing", truncate_and_regrow),
        ("extending with a hole", extend_with_hole),
        ("a write through a mapping", mmap_write),
        ("punching a hole", punch_hole),
    ]
    for label, change in changes:
        for victim, other in ((b, a), (a, b)):
            fresh()
            change(victim)
            check(
                f"{label} ({'clone' if victim == b else 'source'}) moves it to a new clone id",
                not same_stream(victim, other),
            )


def test_decoding(root: Path) -> None:
    """getattrlistbulk's records, decoded, say what lstat says."""
    d = root / "decode"
    (d / "sub").mkdir(parents=True)
    (d / "f").write_bytes(b"x" * 12345)
    (d / "empty").write_bytes(b"")
    os.link(d / "f", d / "hard")
    os.symlink("f", d / "link")
    got = {e.name.decode(): e for e in prefilter.list_dir(str(d))}
    check(
        "decode: every entry listed",
        sorted(got) == ["empty", "f", "hard", "link", "sub"],
        str(sorted(got)),
    )
    st = os.lstat(d / "f")
    f = got["f"]
    check(
        "decode: a file's type, size, links and device",
        (f.objtype, f.size, f.nlink, f.dev) == (prefilter.VREG, 12345, 2, st.st_dev),
        str(f),
    )
    check("decode: an empty file has size 0", got["empty"].size == 0)
    check(
        "decode: a directory",
        got["sub"].objtype == prefilter.VDIR and not got["sub"].mounted_on,
    )
    check(
        "decode: a symlink is neither a file nor a directory",
        got["link"].objtype not in (prefilter.VREG, prefilter.VDIR),
    )
    many = d / "many"
    many.mkdir()
    for i in range(3000):
        (many / f"file-with-a-longish-name-{i:05d}").write_bytes(b"")
    check(
        "decode: a directory larger than one buffer",
        len(prefilter.list_dir(str(many))) == 3000,
    )


def walk(
    scope: Path, min_size: int = 1, excludes: list[str] | None = None
) -> tuple[list[str], list[list[str]], set[str]]:
    """What the prefilter offers fclones, its withheld sets, and every file fclones
    reaches from what it was offered (a directory is walked whole)."""
    w = prefilter.Walk(str(scope), min_size, excludes or [])
    offered: list[str] = []
    w.run(offered.append, 2)
    reach: set[str] = set()
    for p in offered:
        if os.path.isdir(p) and not os.path.islink(p):
            for d, _dirs, files in os.walk(p):
                reach.update(
                    os.path.join(d, f)
                    for f in files
                    if not os.path.islink(os.path.join(d, f))
                )
        else:
            reach.add(p)
    return offered, [files for _size, files in w.sets()], reach


def all_files(scope: Path) -> set[str]:
    return {
        os.path.join(d, f)
        for d, _dirs, files in os.walk(scope)
        for f in files
        if not os.path.islink(os.path.join(d, f))
    }


def test_walk(root: Path) -> None:
    d = root / "walk"
    (d / "deep" / "er").mkdir(parents=True)
    (d / "other" / "x").mkdir(parents=True)
    body = os.urandom(65536)
    (d / "a").write_bytes(body)
    clone(d / "a", d / "deep" / "er" / "b")
    clone(d / "a", d / "deep" / "c")
    (d / "plain").write_bytes(body)
    (d / "deep" / "er" / "sibling").write_bytes(b"s")
    (d / "other" / "x" / "y").write_bytes(b"y")
    offered, sets, reach = walk(d)
    members = sorted(
        str(p) for p in (d / "a", d / "deep" / "er" / "b", d / "deep" / "c")
    )
    check(
        "walk: a clone set is one set",
        len(sets) == 1 and sorted(sets[0]) == members,
        str(sets),
    )
    withheld: set[str] = set(sets[0][1:]) if sets else set()
    check(
        "walk: fclones reaches exactly the files not withheld",
        reach == all_files(d) - withheld,
        str(sorted(reach ^ (all_files(d) - withheld))),
    )
    check("walk: the set's first file is offered", bool(sets) and sets[0][0] in reach)
    # fclones lists a group by path, a shallower path first, and the apply clones
    # from the first file listed. This set's oldest file is its deepest, so
    # offering by age would hand the group a canonical a full hash would not.
    order = root / "order"
    (order / "sub").mkdir(parents=True)
    (order / "sub" / "old").write_bytes(body + b"o")
    clone(order / "sub" / "old", order / "b")
    clone(order / "sub" / "old", order / "a")
    listed = json.loads(
        subprocess.run(
            ["fclones", "group", "--no-ignore", "--hidden", "--min", "1"]
            + ["--format", "json", str(order)],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    )["groups"][0]["files"]
    check(
        "walk: a set is offered and kept in the order fclones lists a group",
        walk(order)[1] == [listed],
        f"{walk(order)[1]} against {listed}",
    )
    check(
        "walk: a subtree holding nothing withheld is offered as one directory",
        str(d / "other") in offered
        and not any(p.startswith(str(d / "other") + "/") for p in offered),
        str(offered),
    )
    nothing, sets2, reach2 = walk(d / "other")
    check(
        "walk: a scope holding nothing withheld is offered as itself",
        nothing == [str(d / "other")]
        and not sets2
        and reach2 == all_files(d / "other"),
        str(nothing),
    )

    # Each of these has a clone, and must still be hashed. One real set keeps
    # the scope split, so the cases are offered on their own.
    cases = root / "cases"
    cases.mkdir()
    (cases / "set1").write_bytes(body + b"1")
    clone(cases / "set1", cases / "set2")
    (cases / "small").write_bytes(b"tiny")
    clone(cases / "small", cases / "small2")
    (cases / "hard").write_bytes(body)
    clone(cases / "hard", cases / "hard2")
    os.link(cases / "hard2", cases / "hard3")
    (cases / "ex").mkdir()
    (cases / "keep").write_bytes(os.urandom(4096))
    clone(cases / "keep", cases / "ex" / "keep2")
    odd = cases / "odd"
    (odd / "nl\nname").mkdir(parents=True)
    (odd / "nl\nname" / "n").write_bytes(body + b"n")
    clone(odd / "nl\nname" / "n", odd / "nl\nname" / "n2")
    (odd / "o").write_bytes(body + b"o")
    clone(odd / "o", odd / "o2")
    (cases / "locked").mkdir()
    (cases / "locked" / "l").write_bytes(b"l")
    os.chmod(cases / "locked", 0)
    try:
        offered, sets, reach = walk(cases, min_size=100, excludes=["**/ex/**"])
    finally:
        # Owner access is all the cleanup needs to recurse.
        os.chmod(cases / "locked", 0o700)
    check(
        "walk: the control set is withheld",
        [sorted(s) for s in sets] == [[str(cases / "set1"), str(cases / "set2")]],
        str(sets),
    )
    check(
        "walk: a clone below --min is hashed",
        {str(cases / "small"), str(cases / "small2")} <= reach,
    )
    check(
        "walk: a hard-linked clone is hashed",
        {str(cases / n) for n in ("hard", "hard2", "hard3")} <= reach,
    )
    check(
        "walk: a pruned exclude is not offered",
        not any(p.startswith(str(cases / "ex")) for p in offered),
        str(offered),
    )
    check(
        "walk: a clone whose twin is excluded is hashed", str(cases / "keep") in reach
    )
    check(
        "walk: a directory holding a name stdin cannot carry goes to fclones whole",
        str(odd) in offered and not any(p.startswith(str(odd) + "/") for p in offered),
    )
    check(
        "walk: an unreadable directory goes to fclones, which reports it",
        str(cases / "locked") in offered,
    )

    # A compressed clone set is hashed: decmpfs keeps the bytes outside the stream.
    comp = root / "compressed"
    comp.mkdir()
    (comp / "src").write_bytes(b"compress me " * 50000)
    subprocess.run(
        ["ditto", "--hfsCompression", str(comp / "src"), str(comp / "z")], check=True
    )
    clone(comp / "z", comp / "z2")
    compressed = bool(os.lstat(comp / "z").st_flags & prefilter.UF_COMPRESSED)
    offered, sets, reach = walk(comp)
    check(
        "walk: a compressed clone set is hashed",
        not compressed or ({str(comp / "z"), str(comp / "z2")} <= reach and not sets),
        f"compressed={compressed} sets={sets}",
    )


def fclones_kept(scope: Path, paths: list[Path], excludes: list[str]) -> set[str]:
    """Which of paths fclones keeps on --stdin input with these excludes. All the
    files hold the same bytes, so every kept file lands in one group."""
    args = [
        "fclones",
        "group",
        "--stdin",
        "--no-ignore",
        "--hidden",
        "--min",
        "1",
        "--format",
        "json",
    ]
    for g in excludes:
        args += ["--exclude", g]
    r = subprocess.run(
        args,
        input="".join(f"{p}\n" for p in paths),
        capture_output=True,
        text=True,
        check=True,
        cwd=scope,
    )
    groups = json.loads(r.stdout)["groups"]
    return {f for g in groups for f in g["files"]}


def test_excludes_against_fclones(root: Path) -> None:
    """_MightExclude must flag every path fclones drops, and _Prune must prune only
    directories whose files fclones drops; both are checked on fclones itself."""
    d = root / "globs"
    rels = [
        "a/target/x",
        "a/targetx/y",
        "a/b/target",
        "Library/Mobile Documents/z",
        "Library/Mobile DocumentsX/z",
        "p/foo.photoslibrary/w",
        "p/foophotoslibrary/w",
        ".Trash/v",
        "u",
        "plain/t",
        "plain/sub/s",
        "q/[x]/r",
        "brace/ab/c",
        "brace/ad/c",
        "deep/one/two/three",
    ]
    paths = [d / r for r in rels]
    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"same\n" * 10)
    patterns = [
        "**/target/**",
        "**/Library/Mobile Documents/**",
        "**/*.photoslibrary/**",
        "**/.Trash/**",
        "plain/*",
        "**/\\[x\\]/**",
        "**/brace/a{b,c}/**",
        "**/one/*/three",
        "*.nothing",
    ]
    kept = fclones_kept(d, paths, patterns)
    check(
        "globs: fclones keeps some and drops some",
        0 < len(kept) < len(paths),
        str(sorted(kept)),
    )
    might = prefilter._MightExclude(patterns)  # pyright: ignore[reportPrivateUsage]
    missed = [str(p) for p in paths if str(p) not in kept and not might.matches(str(p))]
    check(
        "globs: every path fclones drops is flagged (superset)", not missed, str(missed)
    )
    prune = prefilter._Prune(patterns)  # pyright: ignore[reportPrivateUsage]
    wrongly = [
        str(p)
        for p in paths
        if any(prune.matches(str(a)) for a in p.parents) and str(p) in kept
    ]
    check(
        "globs: pruning drops nothing fclones keeps (subset)", not wrongly, str(wrongly)
    )
    check(
        "globs: the default directory excludes are pruned",
        all(
            prune.matches(str(d / r))
            for r in [
                "a/target",
                "Library/Mobile Documents",
                "p/foo.photoslibrary",
                ".Trash",
            ]
        ),
    )
    # fclones also reads extended groups and nested braces, which the chunk
    # reading takes for literal text. Each must be refused, sending the run to the
    # plain walk, unless the superset has since been taught to hold for it.
    for glob in (
        "**/@(target|brace)/**",
        "**/+(target|brace)/**",
        "**/?(a)target/**",
        "**/{target,{brace,q}}/**",
    ):
        dropped = {str(p) for p in paths} - fclones_kept(d, paths, [glob])
        chunks = prefilter._MightExclude([glob])  # pyright: ignore[reportPrivateUsage]
        missed = sorted(p for p in dropped if not chunks.matches(p))
        refused = prefilter.check(str(d), "1", [glob]) is not None
        check(
            f"globs: {glob} is refused, or flagged wherever fclones drops a path",
            refused or not missed,
            str(missed),
        )


def test_check(root: Path) -> None:
    """What the prefilter declines to run on, leaving the scan to the plain walk."""
    d = root / "check"
    d.mkdir()
    read = ["**/target/**", "plain/*", "**/\\[x\\]/**", "**/brace/a{b,c}/**"]
    check(
        "check: a plain scope and the excludes it reads are accepted",
        prefilter.check(str(d), "1", read) is None,
    )
    check(
        "check: an unreadable --min is refused",
        prefilter.check(str(d), "1Q", []) is not None,
    )
    # A scope holding a newline would reach fclones' stdin as two paths, and the
    # second could name a tree outside the scope.
    odd = root / "check\nscope"
    odd.mkdir()
    check(
        "check: a scope a line of stdin cannot carry is refused",
        prefilter.check(str(odd), "1", []) is not None,
    )


def test_min() -> None:
    check("min: a bare number is bytes", prefilter.parse_min("100000") == 100000)
    check(
        "min: 1M is at least fclones' reading",
        (prefilter.parse_min("1M") or 0) >= 1000000,
    )
    check("min: 1MiB is binary", prefilter.parse_min("1MiB") == 1 << 20)
    check(
        "min: nonsense is refused",
        prefilter.parse_min("1Q") is None and prefilter.parse_min("x") is None,
    )


def test_merge() -> None:
    F = engine.FullPath
    groups = [[F("/c"), F("/r")], [F("/x"), F("/y")]]
    shared = [[F("/r"), F("/r2"), F("/r3")], [F("/s"), F("/s2")]]
    merged = engine.merge_shared(groups, shared)
    check(
        "merge: withheld clones join their file's group",
        merged[0] == [F("/c"), F("/r"), F("/r2"), F("/r3")],
        str(merged),
    )
    check(
        "merge: an untouched group is kept as it was", merged[1] == [F("/x"), F("/y")]
    )
    check(
        "merge: a set fclones grouped with nothing is a group of its own",
        merged[2] == [F("/s"), F("/s2")] and len(merged) == 3,
        str(merged),
    )
    check(
        "merge: the report's groups are not modified", groups[0] == [F("/c"), F("/r")]
    )
    # If fclones already discovered a withheld path (e.g. an intermediate
    # directory became readable between prefilter and fclones), merge_shared
    # must not append that path a second time.
    overlap_groups = [[F("/r"), F("/r2")]]
    overlap_merged = engine.merge_shared(
        overlap_groups, [[F("/r"), F("/r2"), F("/r3")]]
    )
    check(
        "merge: a withheld path already in fclones' report is not duplicated",
        overlap_merged == [[F("/r"), F("/r2"), F("/r3")]],
        str(overlap_merged),
    )


def test_multi_scope(root: Path) -> None:
    """Multiple scopes share clone sets across trees, keep unsplit scopes whole,
    and collapse duplicate/nested scopes so no file is paired with itself."""
    d = root / "multi"
    (d / "a" / "sub").mkdir(parents=True)
    (d / "b").mkdir()
    (d / "outside").mkdir()
    body = os.urandom(65536)
    (d / "a" / "shared").write_bytes(body)
    clone(d / "a" / "shared", d / "b" / "shared")
    (d / "b" / "other").write_bytes(b"other")
    w = prefilter.Walk([str(d / "a"), str(d / "b")], 1, [])
    offered: list[str] = []
    w.run(offered.append, 2)
    sets = [files for _size, files in w.sets()]
    check(
        "multi-scope: a cross-scope clone pair forms one set",
        sets == [[str(d / "a" / "shared"), str(d / "b" / "shared")]],
        str(sets),
    )
    check(
        "multi-scope: a scope with nothing withheld is offered whole",
        str(d / "a") in offered and str(d / "b" / "other") in offered,
        str(offered),
    )
    check(
        "multi-scope: the withheld clone in the second scope is not offered",
        str(d / "b" / "shared") not in offered and str(d / "b") not in offered,
        str(offered),
    )

    # A file with refcnt >= 2 (cloned outside the scopes) must not pair with
    # itself when its parent and subdirectory are both passed as scopes.
    (d / "a" / "sub" / "solo").write_bytes(os.urandom(65536))
    clone(d / "a" / "sub" / "solo", d / "outside" / "twin")
    w2 = prefilter.Walk([str(d / "a"), str(d / "a" / "sub"), str(d / "a")], 1, [])
    offered2: list[str] = []
    w2.run(offered2.append, 2)
    sets2 = [files for _size, files in w2.sets()]
    check(
        "multi-scope: overlapping/duplicate scopes do not pair a file with itself",
        not sets2 and offered2 == [str(d / "a")],
        f"sets={sets2} offered={offered2}",
    )

    # A nested scope behind an enterable-but-unlistable (0111) directory is not
    # reached by walking its parent, so the prefilter must keep it as its own
    # root regardless of argument order.
    nested = d / "nested"
    gate = nested / "gate"
    child = gate / "child"
    child.mkdir(parents=True)
    (nested / "c1").write_bytes(os.urandom(65536))
    clone(nested / "c1", nested / "c2")
    (child / "plain").write_bytes(b"child-plain")
    (child / "k1").write_bytes(os.urandom(65536))
    clone(child / "k1", child / "k2")
    os.chmod(gate, 0o111)
    try:
        for order_label, scope_pair in (
            ("parent-first", [str(nested), str(child)]),
            ("child-first", [str(child), str(nested)]),
        ):
            wn = prefilter.Walk(scope_pair, 1, [])
            offered_n: list[str] = []
            wn.run(offered_n.append, 2)
            sets_n = sorted(sorted(files) for _size, files in wn.sets())
            want_sets = sorted(
                [
                    sorted([str(nested / "c1"), str(nested / "c2")]),
                    sorted([str(child / "k1"), str(child / "k2")]),
                ]
            )
            check(
                f"multi-scope: nested scope behind unlistable dir is scanned ({order_label})",
                not wn.incomplete
                and sets_n == want_sets
                and str(child / "plain") in offered_n
                and str(child / "k1") in offered_n
                and str(child / "k2") not in offered_n,
                f"incomplete={wn.incomplete} sets={sets_n} offered={offered_n}",
            )
    finally:
        os.chmod(gate, 0o700)

    # A nested scope inside an excluded directory pruned by its parent walk must
    # not be reopened as a separate root (e.g. --scope ~/Library --scope
    # ~/Library/CloudStorage/Provider under default cloud excludes).
    ex_parent = d / "ex-parent"
    ex_nested = ex_parent / "CloudStorage" / "Provider"
    ex_nested.mkdir(parents=True)
    (ex_nested / "f1").write_bytes(os.urandom(65536))
    clone(ex_nested / "f1", ex_nested / "f2")
    wex = prefilter.Walk([str(ex_parent), str(ex_nested)], 1, ["**/CloudStorage/**"])
    offered_ex: list[str] = []
    wex.run(offered_ex.append, 2)
    check(
        "multi-scope: nested scope under pruned --exclude is not reopened",
        not wex.incomplete
        and not list(wex.sets())
        and offered_ex == [str(ex_parent)],
        f"incomplete={wex.incomplete} sets={list(wex.sets())} offered={offered_ex}",
    )

    # When an intermediate directory is handed whole to fclones without listing
    # (e.g. it holds a newline-named sibling), the prefilter cannot tell whether
    # fclones will reach the nested scope and must fall back to the plain scan.
    opaque = d / "opaque"
    odd = opaque / "odd"
    odd_sub = odd / "sub"
    odd_sub.mkdir(parents=True)
    (odd / "nl\nname").write_bytes(b"odd")
    (odd_sub / "x").write_bytes(os.urandom(65536))
    clone(odd_sub / "x", odd_sub / "y")
    wo = prefilter.Walk([str(opaque), str(odd_sub)], 1, [])
    offered_o: list[str] = []
    wo.run(offered_o.append, 2)
    check(
        "multi-scope: nested scope behind opaque dir triggers plain-scan fallback",
        wo.incomplete and not list(wo.sets()) and not offered_o,
        f"incomplete={wo.incomplete} sets={list(wo.sets())} offered={offered_o}",
    )

    # One directory named two ways (firmlink alias, or different case on a
    # case-insensitive volume) must collapse by (dev, ino) so files are recorded
    # once and never form a clone set with themselves.
    alias = d / "AliasDir"
    inner = alias / "inner"
    inner.mkdir(parents=True)
    (alias / "solo").write_bytes(os.urandom(65536))
    clone(alias / "solo", d / "outside" / "alias-twin")
    (inner / "p1").write_bytes(os.urandom(65536))
    clone(inner / "p1", inner / "p2")

    data_alias = "/System/Volumes/Data" + str(alias)
    if os.path.exists(data_alias) and os.path.samestat(
        os.lstat(alias), os.lstat(data_alias)
    ):
        # Keep the spelling fclones sorts first regardless of argument order,
        # so an independent copy in a sibling scope cannot become canonical
        # ahead of the existing clones when the longer firmlink spelling comes
        # first.
        for order_label, scope_pair in (
            ("short-first", [str(alias), data_alias]),
            ("long-first", [data_alias, str(alias)]),
        ):
            wf = prefilter.Walk(scope_pair, 1, [])
            offered_f: list[str] = []
            wf.run(offered_f.append, 2)
            sets_f = [files for _size, files in wf.sets()]
            check(
                f"multi-scope: firmlink alias collapses to fclones-first spelling ({order_label})",
                sets_f == [[str(inner / "p1"), str(inner / "p2")]],
                f"sets={sets_f} offered={offered_f}",
            )
        # Nested scope where the explicit child spelling sorts earlier than the
        # parent's firmlink spelling: fall back so fclones keeps its canonical
        # order; when the parent has the shorter spelling, collapse cleanly.
        wf2 = prefilter.Walk([str(inner), data_alias], 1, [])
        offered_f2: list[str] = []
        wf2.run(offered_f2.append, 2)
        check(
            "multi-scope: nested scope sorting earlier than firmlink ancestor falls back",
            wf2.incomplete and not list(wf2.sets()) and not offered_f2,
            f"incomplete={wf2.incomplete} sets={list(wf2.sets())} offered={offered_f2}",
        )
        wf2b = prefilter.Walk([data_alias + "/inner", str(alias)], 1, [])
        offered_f2b: list[str] = []
        wf2b.run(offered_f2b.append, 2)
        sets_f2b = [files for _size, files in wf2b.sets()]
        check(
            "multi-scope: longer firmlink nested scope collapses into shorter parent",
            not wf2b.incomplete
            and sets_f2b == [[str(inner / "p1"), str(inner / "p2")]],
            f"incomplete={wf2b.incomplete} sets={sets_f2b} offered={offered_f2b}",
        )

        # An --exclude that matches only one firmlink spelling must fall back to
        # the plain scan rather than drop the non-excluded spelling, while an
        # unrelated default-style exclude still collapses cleanly.
        wf3 = prefilter.Walk([data_alias, str(alias)], 1, [data_alias + "/**"])
        offered_f3: list[str] = []
        wf3.run(offered_f3.append, 2)
        check(
            "multi-scope: firmlink alias with distinguishing --exclude falls back",
            wf3.incomplete and not list(wf3.sets()) and not offered_f3,
            f"incomplete={wf3.incomplete} sets={list(wf3.sets())} offered={offered_f3}",
        )
        wf4 = prefilter.Walk([data_alias, str(alias)], 1, ["**/.Trash/**"])
        offered_f4: list[str] = []
        wf4.run(offered_f4.append, 2)
        check(
            "multi-scope: firmlink alias with unrelated default --exclude still collapses",
            not wf4.incomplete
            and [files for _size, files in wf4.sets()]
            == [[str(inner / "p1"), str(inner / "p2")]],
            f"incomplete={wf4.incomplete} sets={list(wf4.sets())}",
        )
        # An embedded "**" inside a segment crosses "/" in fclones, so it can
        # distinguish firmlink spellings even though _Prune accepts the pattern.
        wf5 = prefilter.Walk([data_alias, str(alias)], 1, ["**/System**private/**"])
        offered_f5: list[str] = []
        wf5.run(offered_f5.append, 2)
        check(
            "multi-scope: firmlink alias with embedded ** --exclude falls back",
            wf5.incomplete and not list(wf5.sets()) and not offered_f5,
            f"incomplete={wf5.incomplete} sets={list(wf5.sets())} offered={offered_f5}",
        )
        # A single correctly cased Data-volume scope with an ordinary exclude
        # must stay prefiltered rather than falling back due to F_GETPATH
        # stripping /System/Volumes/Data.
        wf6 = prefilter.Walk([data_alias], 1, ["*.log"])
        offered_f6: list[str] = []
        wf6.run(offered_f6.append, 2)
        check(
            "multi-scope: single Data-volume scope with ordinary --exclude stays prefiltered",
            not wf6.incomplete
            and [files for _size, files in wf6.sets()]
            == [[data_alias + "/inner/p1", data_alias + "/inner/p2"]],
            f"incomplete={wf6.incomplete} sets={list(wf6.sets())}",
        )
        # A differently cased /SYSTEM/VOLUMES/DATA prefix is normalized to
        # /System/Volumes/Data/... (matching fclones), so --exclude '**/System/**'
        # withholds nothing from it.
        upper_data_alias = "/SYSTEM/VOLUMES/DATA" + str(alias)
        if os.path.exists(upper_data_alias) and os.path.samestat(
            os.lstat(alias), os.lstat(upper_data_alias)
        ):
            wf7 = prefilter.Walk([upper_data_alias], 1, ["**/System/**"])
            offered_f7: list[str] = []
            wf7.run(offered_f7.append, 2)
            check(
                "multi-scope: differently cased Data-volume prefix honors System --exclude",
                not list(wf7.sets()),
                f"incomplete={wf7.incomplete} sets={list(wf7.sets())} offered={offered_f7}",
            )
        # A leading double slash (which macOS pwd -P preserves) must still keep
        # the Data-volume prefix so --exclude '**/System/**' is honored.
        wf8 = prefilter.Walk(["/" + data_alias], 1, ["**/System/**"])
        offered_f8: list[str] = []
        wf8.run(offered_f8.append, 2)
        check(
            "multi-scope: double-slash Data-volume prefix honors System --exclude",
            not list(wf8.sets()),
            f"incomplete={wf8.incomplete} sets={list(wf8.sets())} offered={offered_f8}",
        )

    # A non-permission list_dir failure (e.g. EBADMSG decoding a bulk record)
    # does not prove fclones cannot walk that directory, so a nested scope
    # beneath it must trigger fallback rather than risk overlap.
    orig_list_dir = prefilter.list_dir

    def _ebadmsg_on_gate(path: str) -> list[prefilter.Entry]:
        if path == str(gate):
            raise OSError(errno.EBADMSG, "bad msg", path)
        return orig_list_dir(path)

    prefilter.list_dir = _ebadmsg_on_gate
    try:
        web = prefilter.Walk([str(nested), str(child)], 1, [])
        offered_eb: list[str] = []
        web.run(offered_eb.append, 2)
    finally:
        prefilter.list_dir = orig_list_dir
    check(
        "multi-scope: non-permission bulk error on intermediate dir triggers fallback",
        web.incomplete and not list(web.sets()) and not offered_eb,
        f"incomplete={web.incomplete} sets={list(web.sets())} offered={offered_eb}",
    )

    # An untyped entry (objtype is None) is handed to fclones directly, so a
    # nested scope below that parent must trigger fallback rather than risk
    # fclones walking into the nested scope while clones are withheld there.
    def _untyped_gate_entry(path: str) -> list[prefilter.Entry]:
        entries = orig_list_dir(path)
        if path == str(nested):
            return [
                e._replace(objtype=None) if e.name == b"gate" else e for e in entries
            ]
        return entries

    prefilter.list_dir = _untyped_gate_entry
    try:
        wu = prefilter.Walk([str(nested), str(child)], 1, [])
        offered_u: list[str] = []
        wu.run(offered_u.append, 2)
    finally:
        prefilter.list_dir = orig_list_dir
    check(
        "multi-scope: untyped intermediate entry triggers fallback for nested scope",
        wu.incomplete and not list(wu.sets()) and not offered_u,
        f"incomplete={wu.incomplete} sets={list(wu.sets())} offered={offered_u}",
    )

    # An untyped sibling that is NOT an ancestor of the nested scope must not
    # disable prefiltering for a reachable nested scope.
    def _untyped_sibling_entry(path: str) -> list[prefilter.Entry]:
        entries = orig_list_dir(path)
        if path == str(alias):
            return [
                e._replace(objtype=None) if e.name == b"solo" else e for e in entries
            ]
        return entries

    prefilter.list_dir = _untyped_sibling_entry
    try:
        wus = prefilter.Walk([str(alias), str(inner)], 1, [])
        offered_us: list[str] = []
        wus.run(offered_us.append, 2)
        sets_us = [files for _size, files in wus.sets()]
    finally:
        prefilter.list_dir = orig_list_dir
    check(
        "multi-scope: untyped unrelated sibling does not disable prefiltering",
        not wus.incomplete and sets_us == [[str(inner / "p1"), str(inner / "p2")]],
        f"incomplete={wus.incomplete} sets={sets_us} offered={offered_us}",
    )

    # At a firmlink boundary, getattrlistbulk can report a different inode than
    # lstat does for the same directory. Marking an opaque directory under both
    # IDs ensures a nested scope beneath it still triggers fallback.
    def _firmlink_id_on_odd(path: str) -> list[prefilter.Entry]:
        entries = orig_list_dir(path)
        if path == str(opaque):
            return [
                e._replace(ino=e.ino + 999_999) if e.name == b"odd" else e
                for e in entries
            ]
        return entries

    prefilter.list_dir = _firmlink_id_on_odd
    try:
        wfm = prefilter.Walk([str(opaque), str(odd_sub)], 1, [])
        offered_fm: list[str] = []
        wfm.run(offered_fm.append, 2)
    finally:
        prefilter.list_dir = orig_list_dir
    check(
        "multi-scope: opaque dir with mismatched bulk vs lstat id triggers fallback",
        wfm.incomplete and not list(wfm.sets()) and not offered_fm,
        f"incomplete={wfm.incomplete} sets={list(wfm.sets())} offered={offered_fm}",
    )

    # Same bulk-vs-lstat mismatch when the nested scope itself is reachable
    # (not opaque): the parent's walk already reached it, so it must not be
    # kept as a second root (which would offer the parent whole while
    # withholding clones from the child).
    def _firmlink_id_on_inner(path: str) -> list[prefilter.Entry]:
        entries = orig_list_dir(path)
        if path == str(alias):
            return [
                e._replace(ino=e.ino + 999_999) if e.name == b"inner" else e
                for e in entries
            ]
        return entries

    prefilter.list_dir = _firmlink_id_on_inner
    try:
        wfm2 = prefilter.Walk([str(alias), str(inner)], 1, [])
        offered_fm2: list[str] = []
        wfm2.run(offered_fm2.append, 2)
        sets_fm2 = [files for _size, files in wfm2.sets()]
    finally:
        prefilter.list_dir = orig_list_dir
    check(
        "multi-scope: reachable nested scope with mismatched bulk vs lstat id collapses",
        not wfm2.incomplete
        and wfm2.scopes == [str(alias)]
        and sets_fm2 == [[str(inner / "p1"), str(inner / "p2")]]
        and str(alias) not in offered_fm2
        and str(inner / "p2") not in offered_fm2,
        f"incomplete={wfm2.incomplete} scopes={wfm2.scopes} sets={sets_fm2} offered={offered_fm2}",
    )

    # A same-device directory with mounted_on=True is skipped by the prefilter
    # but traversed by fclones --one-fs, so a nested scope beneath it must
    # trigger fallback rather than risk double-counting.
    def _mounted_on_gate(path: str) -> list[prefilter.Entry]:
        entries = orig_list_dir(path)
        if path == str(nested):
            return [
                e._replace(mounted_on=True) if e.name == b"gate" else e
                for e in entries
            ]
        return entries

    prefilter.list_dir = _mounted_on_gate
    try:
        wmnt = prefilter.Walk([str(nested), str(child)], 1, [])
        offered_mnt: list[str] = []
        wmnt.run(offered_mnt.append, 2)
    finally:
        prefilter.list_dir = orig_list_dir
    check(
        "multi-scope: same-device mounted_on intermediate dir triggers fallback",
        wmnt.incomplete and not list(wmnt.sets()) and not offered_mnt,
        f"incomplete={wmnt.incomplete} sets={list(wmnt.sets())} offered={offered_mnt}",
    )

    # A firmlinked scope like /usr/local must see its backing Data-volume parent
    # (/System/Volumes/Data/usr) in _dir_ancestors so an opaque parent cannot
    # race with it in the same wave.
    if os.path.isdir("/usr/local") and os.path.isdir("/System/Volumes/Data/usr"):
        st_data_usr = os.lstat("/System/Volumes/Data/usr")
        st_usr_local = os.lstat("/usr/local")
        anc_local = prefilter._dir_ancestors(  # pyright: ignore[reportPrivateUsage]
            "/usr/local", st_usr_local.st_dev
        )
        check(
            "multi-scope: firmlinked scope sees its backing Data-volume ancestor",
            (st_data_usr.st_dev, st_data_usr.st_ino) in anc_local,
            f"want={(st_data_usr.st_dev, st_data_usr.st_ino)} in {anc_local}",
        )

    lower_alias = str(d / "aliasdir")
    if os.path.exists(lower_alias) and os.path.samestat(
        os.lstat(alias), os.lstat(lower_alias)
    ):
        wc = prefilter.Walk([str(alias), lower_alias], 1, [])
        offered_c: list[str] = []
        wc.run(offered_c.append, 2)
        sets_c = [files for _size, files in wc.sets()]
        check(
            "multi-scope: case-insensitive alias of same directory collapses by (dev, ino)",
            sets_c == [[str(inner / "p1"), str(inner / "p2")]],
            f"sets={sets_c} offered={offered_c}",
        )
        wc2 = prefilter.Walk([lower_alias + "/inner", str(alias)], 1, [])
        offered_c2: list[str] = []
        wc2.run(offered_c2.append, 2)
        sets_c2 = [files for _size, files in wc2.sets()]
        check(
            "multi-scope: nested scope with different case collapses into parent",
            sets_c2 == [[str(inner / "p1"), str(inner / "p2")]],
            f"sets={sets_c2} offered={offered_c2}",
        )
        # Nested scope spelled in uppercase (which sorts before lowercase in
        # ASCII) still collapses into its parent because fclones normalizes
        # both to the on-disk casing.
        wc2b = prefilter.Walk([str(alias), str(alias / "INNER")], 1, [])
        offered_c2b: list[str] = []
        wc2b.run(offered_c2b.append, 2)
        sets_c2b = [files for _size, files in wc2b.sets()]
        check(
            "multi-scope: uppercase nested scope collapses into parent (fclones normalizes case)",
            not wc2b.incomplete
            and sets_c2b == [[str(inner / "p1"), str(inner / "p2")]],
            f"incomplete={wc2b.incomplete} sets={sets_c2b} offered={offered_c2b}",
        )
        # Parent passed with non-canonical casing still emits the on-disk casing
        # that fclones reports, so merge_shared() joins representatives cleanly.
        wc2c = prefilter.Walk([lower_alias, str(inner)], 1, [])
        offered_c2c: list[str] = []
        wc2c.run(offered_c2c.append, 2)
        sets_c2c = [files for _size, files in wc2c.sets()]
        check(
            "multi-scope: differently cased parent emits on-disk case for shared report",
            not wc2c.incomplete
            and sets_c2c == [[str(inner / "p1"), str(inner / "p2")]],
            f"incomplete={wc2c.incomplete} sets={sets_c2c} offered={offered_c2c}",
        )
        # Case-only scope aliases normalize to on-disk case (matching fclones):
        # an ordinary exclude like *.log keeps prefiltering active, while an
        # exclude matching the on-disk case withholds nothing.
        wc3 = prefilter.Walk([str(alias), lower_alias], 1, ["*.log"])
        offered_c3: list[str] = []
        wc3.run(offered_c3.append, 2)
        check(
            "multi-scope: case-only scope alias with ordinary --exclude stays prefiltered",
            not wc3.incomplete
            and [files for _size, files in wc3.sets()]
            == [[str(inner / "p1"), str(inner / "p2")]],
            f"incomplete={wc3.incomplete} sets={list(wc3.sets())} offered={offered_c3}",
        )
        wc4 = prefilter.Walk([lower_alias], 1, ["**/AliasDir/**"])
        offered_c4: list[str] = []
        wc4.run(offered_c4.append, 2)
        check(
            "multi-scope: differently cased scope honors on-disk case --exclude",
            not list(wc4.sets()),
            f"incomplete={wc4.incomplete} sets={list(wc4.sets())} offered={offered_c4}",
        )
        # Pin against real fclones that a differently cased scope with *.log
        # reports the on-disk casing and keeps the files.
        fc_lower = json.loads(
            subprocess.run(
                [
                    "fclones",
                    "group",
                    "--no-ignore",
                    "--hidden",
                    "--min",
                    "1",
                    "--exclude",
                    "*.log",
                    "--format",
                    "json",
                    lower_alias,
                ],
                capture_output=True,
                text=True,
                check=True,
            ).stdout
        )["groups"]
        check(
            "multi-scope: real fclones reports on-disk case for differently cased scope",
            [g["files"] for g in fc_lower]
            == [[str(inner / "p1"), str(inner / "p2")]],
            str(fc_lower),
        )

    # A scope with a symlink in an ancestor component must never be rewritten
    # to the symlink target (preserving the apply engine's O_NOFOLLOW_ANY guard).
    sym_target = d / "sym-target" / "leaf"
    sym_target.mkdir(parents=True)
    sym_link = d / "sym-link"
    os.symlink(d / "sym-target", sym_link)
    check(
        "multi-scope: _fclones_spelling refuses a scope with an ancestor symlink",
        prefilter._fclones_spelling(  # pyright: ignore[reportPrivateUsage]
            str(sym_link / "leaf")
        )
        is None,
    )

    # Filesystem root must never list itself as its own ancestor.
    st_root = os.lstat("/")
    anc_root = prefilter._dir_ancestors(  # pyright: ignore[reportPrivateUsage]
        "/", st_root.st_dev
    )
    check(
        "multi-scope: filesystem root is not in its own ancestor set",
        (st_root.st_dev, st_root.st_ino) not in anc_root,
        str(anc_root),
    )

    # When two separately queued roots overlap during the walk (e.g. across a
    # firmlink boundary where lexical parents do not connect them), fall back to
    # the plain scan rather than silently dropping the colliding directory edge.
    orig_ancestors = prefilter._dir_ancestors  # pyright: ignore[reportPrivateUsage]
    prefilter._dir_ancestors = (  # type: ignore[assignment]  # pyright: ignore[reportPrivateUsage]
        lambda _path, _dev: set()
    )
    try:
        wcol = prefilter.Walk([str(alias), str(inner)], 1, [])
        offered_col: list[str] = []
        wcol.run(offered_col.append, 2)
    finally:
        prefilter._dir_ancestors = orig_ancestors  # pyright: ignore[reportPrivateUsage]
    check(
        "multi-scope: overlapping roots without lexical ancestry trigger fallback",
        wcol.incomplete and not list(wcol.sets()) and not offered_col,
        f"incomplete={wcol.incomplete} sets={list(wcol.sets())} offered={offered_col}",
    )

    check(
        "multi-scope: check refuses scopes on different volumes",
        prefilter.check([str(d / "a"), "/dev"], "1", []) is not None,
    )


def main() -> int:
    root = Path(tempfile.mkdtemp(dir="/private/tmp", prefix="apfsdedupe-prefilter."))
    try:
        test_clone_id_semantics(root)
        test_decoding(root)
        test_walk(root)
        test_multi_scope(root)
        test_excludes_against_fclones(root)
        test_check(root)
        test_min()
        test_merge()
    finally:
        shutil.rmtree(root, ignore_errors=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
