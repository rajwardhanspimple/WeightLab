"""Build one clean Basalt checkout using the pinned recipe; never touch WeightLab core."""

import argparse
import subprocess as sp
from pathlib import Path

from gate import HERE, E, need, probe, sha, write_once


def build(root, patched):
    root = Path(root).resolve()
    need(root.is_dir(), "supply a dedicated, fresh Basalt checkout")

    def run(*cmd):
        sp.run(cmd, cwd=root, check=True)

    head = probe("git", "-C", root, "rev-parse", "HEAD")["stdout"]
    need(head == E["commit"], "wrong commit")
    need(probe("git", "-C", root, "rev-parse", E["tag"] + "^{commit}")["stdout"] == head, "wrong tag")
    need(not probe("git", "-C", root, "status", "--porcelain")["stdout"], "use a pristine checkout")
    need(
        not (root / "bin/basalt").exists() and not (root / "build").exists(),
        "use a fresh build directory",
    )
    patch = HERE / "basalt-v0.8.0.patch"
    need(sha(patch) == E["patch_sha256"], "patch changed")
    if patched:
        run("git", "apply", "--check", str(patch))
        run("git", "apply", "--index", str(patch))
        for name, v in E["patched_files_sha256"].items():
            need(sha(root / name) == v, "patched contents mismatch")
    run("uv", "sync", "--frozen", "--no-dev")
    run(*E["configure"])
    run(*E["build"])
    tool = root / "bin/basalt"
    write_once(
        root / "w8-build.json",
        {
            "commit": head,
            "binary_sha256": sha(tool),
            "patch_sha256": E["patch_sha256"] if patched else None,
            "configure": E["configure"],
            "build": E["build"],
        },
    )
    run(tool, "--list-flags")
    run(tool, "doctor")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("tree", type=Path)
    cli.add_argument("--patched", action="store_true")
    args = cli.parse_args()
    build(args.tree, args.patched)
