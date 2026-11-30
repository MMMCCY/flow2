import argparse
from pathlib import Path

from .render import render


def main():
    parser = argparse.ArgumentParser(description="Draw depth/time inversion plates from saved assets")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    render(args.manifest, args.out)


if __name__ == "__main__":
    main()
