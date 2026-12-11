"""Check the prepared station's source files and actual deployment module path."""
import hashlib
import json
from pathlib import Path
import sys


def main(root: Path) -> int:
    example = Path(__file__).resolve().parent
    manifest = json.loads((example / "patches/station-files.json").read_text())
    errors = []
    for name, versions in manifest.items():
        path = root / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != versions["after"]:
            errors.append(f"Missing or different station file: {path}")
    target = example / "deploy/tomato_agent"
    if (root / "deploy/tomato_agent").resolve() != target:
        errors.append(f"Station deploy/tomato_agent must resolve to {target}")
    if not (root / ".venv/bin/python").is_file():
        errors.append(f"Missing station interpreter under {root}/.venv")
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    print(f"Verified {len(manifest)} station files and harvest module at {target}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(Path(sys.argv[1])))
