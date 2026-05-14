"""Migrate § (section sign) delimited Markdown memory files into PG memory store.

Usage:
    python infra/migrate_md.py FILE [FILE ...] [--source NAME] [--trust 0.8]

Each input file is split on `§`; empty entries and the placeholder `_` are
skipped. Each entry becomes a row in `memories` with `metadata.origin=<source>`
and `metadata.file=<basename>`.

Env:
    HERMES_PG_DSN   (default: postgresql://hermes:hermes@localhost:5432/hermes)

The plugin must be importable. Either install it into your Hermes plugins
directory or set PYTHONPATH to the repo root, e.g.:

    PYTHONPATH=. python infra/migrate_md.py path/to/MEMORY.md --source memory_md
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
PLUGIN_DIR = REPO_ROOT / "hermes-pg-memory"


def _load_plugin():
    """Load the hyphenated plugin dir as a synthetic package."""
    pkg_name = "_hermes_pg_memory"
    if pkg_name not in sys.modules:
        pkg_spec = importlib.util.spec_from_loader(pkg_name, loader=None, is_package=True)
        pkg = importlib.util.module_from_spec(pkg_spec)
        pkg.__path__ = [str(PLUGIN_DIR)]
        sys.modules[pkg_name] = pkg
    for sub in ("schema", "embed", "store"):
        spec = importlib.util.spec_from_file_location(
            f"{pkg_name}.{sub}", str(PLUGIN_DIR / f"{sub}.py")
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
    return (
        sys.modules[f"{pkg_name}.schema"].PgConnection,
        sys.modules[f"{pkg_name}.embed"].Embedder,
        sys.modules[f"{pkg_name}.store"].MemoryStore,
    )


def _entries(path: Path) -> list[str]:
    raw = path.read_text(encoding="utf-8")
    parts = [p.strip() for p in raw.split("§")]
    return [p for p in parts if p and p != "_"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="+", type=Path, help="Markdown files to migrate")
    parser.add_argument("--source", default="md_import", help="Memory source tag")
    parser.add_argument("--trust", type=float, default=0.8, help="Trust score 0.0-1.0")
    args = parser.parse_args()

    missing = [p for p in args.files if not p.exists()]
    if missing:
        print(f"error: file(s) not found: {', '.join(str(p) for p in missing)}", file=sys.stderr)
        return 2

    PgConnection, Embedder, MemoryStore = _load_plugin()
    dsn = os.environ.get(
        "HERMES_PG_DSN", "postgresql://hermes:hermes@localhost:5432/hermes"
    )
    db = PgConnection(dsn)
    db.connect()
    db.ensure_schema()
    store = MemoryStore(db, Embedder())

    total = 0
    try:
        for path in args.files:
            for content in _entries(path):
                mid = store.store_memory(
                    content=content,
                    metadata={"origin": args.source, "file": path.name},
                    trust_score=args.trust,
                    source=args.source,
                )
                if mid:
                    total += 1
                    print(f"  + {args.source}: {content[:80]}")
        print(f"\nMigrated {total} entries")
        print("Stats:", store.get_stats())
    finally:
        db.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
