r"""Code hash: one sha256 over the code of the entry, which can be recomputed from the published files.

Evidence files in docs/ are stamped with the code hash of the run that made them (bench/provenance.py), next to the
commit. The published repository is a fresh git history, so development commit hashes do not resolve there; the code
hash does: recompute it on the published tree and compare.

Definition. Files = every git-tracked file except docs/**, *.md, files named LICENSE and files named .gitignore (texts and
evidence, which change after the release runs without changing what runs). For each file, in byte order of the path:
"<sha256 of the content>  <path>\n" (exactly the lines sha256sum prints); code hash = sha256 of those lines. In a shell:

  git ls-files | grep -vE '^docs/|\.md$|(^|/)(LICENSE|\.gitignore)$' | LC_ALL=C sort | xargs sha256sum | sha256sum

Without git (the docker image has no .git; a git archive export) the files are found by walking the tree instead,
skipping .git/, __pycache__/, .pytest_cache/, *.pyc, what .gitignore and .dockerignore keep out (*.npz, *.pt, *.pth,
runs/, weights/, data/ except data/umb/ and data/reserved_manifest.json; none of it is tracked) and out/ (the usual docker output directory), so a clean
checkout gives the same hash with or without git. Any other untracked file in the tree changes the walked hash: compare
the per-file lists (--list) to find it.

  python bench/code_hash.py [--root DIR] [--rev COMMIT] [--out FILE] [--list FILE]
    --rev: the code hash of a commit of this repository (git ls-tree / git show; needs the history)
    --out: write "<code hash>" plus the file count and the method; --list: the per-file sha256sum lines
Standard library only.
"""
import argparse
import fnmatch
import hashlib
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WALK_SKIP_DIRS = {".git", "__pycache__", ".pytest_cache"}
WALK_SKIP_FILES = ("*.pyc", "*.npz", "*.pt", "*.pth")
WALK_SKIP_TOP = {"runs", "weights", "out"}


def excluded(path):
    name = path.rsplit("/", 1)[-1]
    return path.startswith("docs/") or path.endswith(".md") or name in ("LICENSE", ".gitignore")


def _git(root, *args, text=True):
    return subprocess.run(["git", "-C", str(root), *args], capture_output=True, check=True, text=text).stdout


def tracked_files(root):
    """Paths of the git-tracked files under root, or None when root is not a git work tree."""
    try:
        if _git(root, "rev-parse", "--is-inside-work-tree").strip() != "true":
            return None
        top = Path(_git(root, "rev-parse", "--show-toplevel").strip()).resolve()
        if top != Path(root).resolve():
            return None
        return [p for p in _git(root, "ls-files", "-z").split("\0") if p]
    except (OSError, subprocess.CalledProcessError):
        return None


def walked_files(root):
    out = []
    for d, dirs, files in os.walk(root):
        rel = os.path.relpath(d, root).replace(os.sep, "/")
        dirs[:] = sorted(x for x in dirs if x not in WALK_SKIP_DIRS and not (rel == "." and x in WALK_SKIP_TOP))
        if rel == "data":
            dirs[:] = [x for x in dirs if x == "umb"]
            files = [f for f in files if f == "reserved_manifest.json"]
        for f in files:
            if any(fnmatch.fnmatch(f, pat) for pat in WALK_SKIP_FILES):
                continue
            out.append(os.path.relpath(os.path.join(d, f), root).replace(os.sep, "/"))
    return out


def file_sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lines_from_tree(root):
    root = Path(root)
    files = tracked_files(root)
    method = "git ls-files"
    if files is None:
        files, method = walked_files(root), "tree walk (no git)"
    paths = sorted((p for p in files if not excluded(p)), key=lambda s: s.encode())
    lines = []
    for p in paths:
        fp = root / p
        if fp.is_symlink():
            digest = hashlib.sha256(os.readlink(fp).encode()).hexdigest()   # git stores a symlink's target
        else:
            digest = file_sha256(fp)
        lines.append(f"{digest}  {p}\n")
    return lines, method


def lines_from_rev(root, rev):
    entries = _git(root, "ls-tree", "-r", "-z", rev).split("\0")
    files = []
    for e in entries:
        if not e:
            continue
        meta, path = e.split("\t", 1)
        mode, kind, obj = meta.split()
        if kind == "blob" and not excluded(path):
            files.append((path, obj))
    lines = []
    for path, obj in sorted(files, key=lambda t: t[0].encode()):
        data = subprocess.run(["git", "-C", str(root), "cat-file", "blob", obj], capture_output=True, check=True).stdout
        lines.append(f"{hashlib.sha256(data).hexdigest()}  {path}\n")
    return lines, f"git ls-tree {rev}"


def code_hash(root=ROOT, rev=None):
    """(code hash, per-file lines, method) of the tree at root, or of commit rev of the repository at root."""
    lines, method = lines_from_rev(root, rev) if rev else lines_from_tree(root)
    return hashlib.sha256("".join(lines).encode()).hexdigest(), lines, method


def main(argv=None):
    ap = argparse.ArgumentParser(description="code hash of the entry (see the module docstring)")
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--rev", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--list", default=None)
    a = ap.parse_args(argv)
    h, lines, method = code_hash(a.root, a.rev)
    print(f"code hash {h} ({len(lines)} files, {method})")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(f"{h}\nfiles {len(lines)}\nmethod {method}\ndefinition bench/code_hash.py\n")
    if a.list:
        Path(a.list).write_text("".join(lines))
    return h


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
