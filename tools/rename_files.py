#!/usr/bin/env python3
"""
Bulk file renaming utility for textile data treatment.

This script recursively renames files in a folder and all its subfolders,
replacing a specified sequence in filenames with another sequence.

Usage:
    python rename_files.py <folder_path> <old_sequence> <new_sequence> [--dry-run]

Arguments:
    folder_path: Root folder to search for files
    old_sequence: Text sequence to replace in filenames
    new_sequence: Text sequence to replace with
    --dry-run: Show what would be renamed without actually doing it

Examples:
    # Replace "old_text" with "new_text" in all files under data/
    python rename_files.py data/ old_text new_text

    # Dry run to see what would change
    python rename_files.py data/ old_text new_text --dry-run

    # Replace sample naming pattern
    python rename_files.py Data/ "W6_100" "W6-100"
"""

import os
import sys
from pathlib import Path
import argparse


def rename_files(root_path: str, old_seq: str, new_seq: str, dry_run: bool = False) -> None:
    """
    Recursively rename files containing old_seq, replacing it with new_seq.

    Args:
        root_path: Root directory to search
        old_seq: Sequence to replace
        new_seq: Replacement sequence
        dry_run: If True, only show what would be renamed
    """
    root = Path(root_path)

    if not root.exists():
        print(f"Error: Path '{root_path}' does not exist")
        return

    if not root.is_dir():
        print(f"Error: '{root_path}' is not a directory")
        return

    renamed_count = 0
    total_files = 0

    print(f"{'DRY RUN: ' if dry_run else ''}Scanning directory: {root_path}")
    print(f"Replacing '{old_seq}' with '{new_seq}' in filenames")
    print("-" * 60)

    # Walk through all files recursively
    for file_path in root.rglob('*'):
        if file_path.is_file():
            total_files += 1
            old_name = file_path.name

            # Check if the filename contains the old sequence
            if old_seq in old_name:
                new_name = old_name.replace(old_seq, new_seq)
                new_path = file_path.parent / new_name

                print(f"  {file_path} -> {new_path}")

                if not dry_run:
                    try:
                        file_path.rename(new_path)
                        renamed_count += 1
                    except Exception as e:
                        print(f"    Error renaming {file_path}: {e}")
                else:
                    renamed_count += 1

    print("-" * 60)
    print(f"Total files scanned: {total_files}")
    print(f"Files {'that would be ' if dry_run else ''}renamed: {renamed_count}")


def main():
    parser = argparse.ArgumentParser(
        description="Bulk rename files by replacing text sequences in filenames",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rename_files.py data/ old_text new_text
  python rename_files.py data/ old_text new_text --dry-run
  python rename_files.py Data/ "W6_100" "W6-100"
        """
    )

    parser.add_argument("folder_path", help="Root folder to search for files")
    parser.add_argument("old_sequence", help="Text sequence to replace in filenames")
    parser.add_argument("new_sequence", help="Text sequence to replace with")
    parser.add_argument("--dry-run", action="store_true",
                       help="Show what would be renamed without actually doing it")

    args = parser.parse_args()

    # Validate arguments
    if not args.old_sequence:
        print("Error: old_sequence cannot be empty")
        sys.exit(1)

    rename_files(args.folder_path, args.old_sequence, args.new_sequence, args.dry_run)


if __name__ == "__main__":
    main()