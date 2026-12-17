"""Build (or rebuild) the vector index from data/*.md.

    python scripts/build_index.py            # skip if index exists
    python scripts/build_index.py --force    # rebuild
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.indexer import build_index  # noqa: E402

if __name__ == "__main__":
    force = "--force" in sys.argv
    meta = build_index(force=force)
    print("Index ready:")
    for k, v in meta.items():
        print(f"  {k:15} {v}")
