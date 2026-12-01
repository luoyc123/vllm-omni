"""Check patched source identity and runtime files without importing NPU code."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args()
    manifest = json.loads((Path(__file__).resolve().parent / 'MANIFEST.json').read_text())
    files = {**manifest['source_guards'], **manifest['runtime_files']}
    mismatches = []
    for relative, expected in files.items():
        source = args.project / relative
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            mismatches.append(relative)
    print(json.dumps({'checked': len(files), 'mismatches': mismatches,
        'scope': 'Selected patched sources and runtime files only; no dependency or inference validation.'}, indent=2))
    if mismatches:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
