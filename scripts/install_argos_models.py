#!/usr/bin/env python3
import argparse

from argostranslate import package


def main() -> None:
    parser = argparse.ArgumentParser(description="Install Argos translation packages used by ILTP")
    parser.add_argument("source", nargs="?", default="ar")
    parser.add_argument("targets", nargs="*", default=["en"])
    args = parser.parse_args()

    package.update_package_index()
    available = package.get_available_packages()
    for target in args.targets:
        candidate = next(
            (item for item in available if item.from_code == args.source and item.to_code == target),
            None,
        )
        if candidate is None:
            raise SystemExit(f"No Argos package is available for {args.source} -> {target}")
        print(f"Installing Argos {args.source} -> {target}...")
        package.install_from_path(candidate.download())


if __name__ == "__main__":
    main()
