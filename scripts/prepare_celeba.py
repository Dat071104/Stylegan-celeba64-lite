# -*- coding: utf-8 -*-
"""
scripts/prepare_celeba.py
=========================
Phase 0.5 -- CelebA Dataset Preparation Helper

PURPOSE:
  Detect, validate, or extract a local CelebA aligned image dataset so that
  Phase 1 (dataset pipeline) can be run.

NEVER creates synthetic / fake images.

USAGE:
  python scripts/prepare_celeba.py
  python scripts/prepare_celeba.py --root data/celeba
  python scripts/prepare_celeba.py --fix          # attempt safe layout fix
"""

import argparse
import io
import os
import shutil
import sys
import zipfile
from pathlib import Path

# ---------------------------------------------------------------------------
# Force UTF-8 stdout so Unicode characters never cause cp1252 encode errors.
# Falls back gracefully on older Python or when stdout is not a TextIOWrapper.
# ---------------------------------------------------------------------------
try:
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
    sys.stderr = io.TextIOWrapper(sys.stderr.buffer, encoding="utf-8", errors="replace")
except AttributeError:
    pass  # already wrapped or running in an environment that doesn't need it


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Canonical target layout required by dataset.py and rule.md
TARGET_DIR = Path("data/celeba/img_align_celeba")

# Candidate zip locations to check (relative to project root)
ZIP_CANDIDATES = [
    Path("data/celeba/img_align_celeba.zip"),
    Path("data/celeba/celeba-dataset.zip"),
    Path("data/img_align_celeba.zip"),
    Path("data/celeba.zip"),
    Path("img_align_celeba.zip"),
]

# Alternative flattened/nested layouts the script can detect and fix
CANDIDATE_LAYOUTS = [
    # Correct target (already in place)
    Path("data/celeba/img_align_celeba"),
    # Missing top-level celeba folder
    Path("data/img_align_celeba"),
    # Bare root (someone dropped them right here)
    Path("img_align_celeba"),
    # Double-nested (common Kaggle extraction artifact)
    Path("data/celeba/img_align_celeba/img_align_celeba"),
]

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def count_images(folder: Path) -> int:
    """Return the number of image files directly inside *folder* (not recursive)."""
    if not folder.is_dir():
        return 0
    return sum(
        1
        for f in folder.iterdir()
        if f.is_file() and f.suffix.lower() in IMAGE_EXTENSIONS
    )


def find_existing_layout():
    """
    Scan CANDIDATE_LAYOUTS and return the first one that contains at least
    one image, together with the image count.

    Returns (None, 0) if nothing is found.
    """
    for candidate in CANDIDATE_LAYOUTS:
        n = count_images(candidate)
        if n > 0:
            return candidate, n
    return None, 0


def find_zip():
    """Return the first existing zip from ZIP_CANDIDATES, or None."""
    for z in ZIP_CANDIDATES:
        if z.is_file():
            return z
    return None


def extract_zip(zip_path: Path, extract_to: Path) -> bool:
    """
    Extract *zip_path* into *extract_to*.
    Returns True on success, False on failure.
    """
    try:
        extract_to.mkdir(parents=True, exist_ok=True)
        print("[EXTRACT] Opening zip: {}".format(zip_path))
        with zipfile.ZipFile(zip_path, "r") as zf:
            names = zf.namelist()
            print("[EXTRACT] Zip contains {:,} entries.".format(len(names)))
            zf.extractall(extract_to)
        print("[EXTRACT] Extraction complete -> {}".format(extract_to))
        return True
    except zipfile.BadZipFile as exc:
        print("[ERROR] Bad zip file: {}".format(exc))
        return False
    except Exception as exc:
        print("[ERROR] Extraction failed: {}".format(exc))
        return False


def fix_nested_layout(src: Path) -> bool:
    """
    Safely fix a double-nested layout:
      data/celeba/img_align_celeba/img_align_celeba -> data/celeba/img_align_celeba

    Strategy (robust against non-empty parent dir):
      1. Move  data/celeba/img_align_celeba/img_align_celeba -> data/celeba/_img_tmp
      2. Rename data/celeba/img_align_celeba -> data/celeba/_img_old  (frees the target name)
      3. Move  data/celeba/_img_tmp          -> data/celeba/img_align_celeba
      4. Remove data/celeba/_img_old (should be empty; if not, warn but do not abort)

    Only executes when --fix flag is passed.
    Returns True if fix was applied.
    """
    double_nested = Path("data/celeba/img_align_celeba/img_align_celeba")
    if not (src == double_nested and src.is_dir()):
        return False

    real_count = count_images(src)
    if real_count == 0:
        print("[FIX] Double-nested folder found but contains no images -- skipping fix.")
        return False

    parent = Path("data/celeba/img_align_celeba")  # this IS the parent (contains src)
    tmp    = Path("data/celeba/_img_tmp")           # intermediate safe name
    old    = Path("data/celeba/_img_old")           # renamed parent (frees target name)

    # Clean up any stale temp dirs from a previous failed attempt
    for stale in (tmp, old):
        if stale.exists():
            print("[FIX] Removing stale temp path: {}".format(stale))
            shutil.rmtree(str(stale))

    print("[FIX] Step 1: {} -> {}".format(src, tmp))
    shutil.move(str(src), str(tmp))         # inner dir is now at tmp

    print("[FIX] Step 2: {} -> {} (frees target name)".format(parent, old))
    parent.rename(old)                      # parent (now has no inner dir) -> old

    print("[FIX] Step 3: {} -> {}".format(tmp, parent))
    shutil.move(str(tmp), str(parent))      # tmp -> correct canonical path

    # Step 4: remove the now-empty (or nearly-empty) _img_old dir
    try:
        remaining = list(old.iterdir())
        if remaining:
            print("[FIX] Warning: _img_old still has {} item(s) -- keeping it for safety.".format(len(remaining)))
            print("[FIX] You may inspect and delete manually: {}".format(old))
        else:
            old.rmdir()
            print("[FIX] Step 4: removed empty {}".format(old))
    except Exception as exc:
        print("[FIX] Warning: could not remove {}: {}".format(old, exc))

    final_count = count_images(parent)
    print("[FIX] Layout corrected. Final image count in target: {:,}".format(final_count))
    return True


def move_to_target(src: Path, fix: bool) -> bool:
    """
    Attempt to move *src* to TARGET_DIR.
    Only performs move when fix=True; otherwise just prints instructions.
    """
    if src == TARGET_DIR:
        return True  # already in target, nothing to do

    print("\n" + "=" * 60)
    print("[LAYOUT MISMATCH] Images found at: {}".format(src))
    print("[LAYOUT MISMATCH] Required target : {}".format(TARGET_DIR))

    if fix:
        if src == Path("data/celeba/img_align_celeba/img_align_celeba"):
            return fix_nested_layout(src)
        else:
            print("[FIX] Moving {} -> {}".format(src, TARGET_DIR))
            TARGET_DIR.parent.mkdir(parents=True, exist_ok=True)
            try:
                shutil.move(str(src), str(TARGET_DIR))
                print("[FIX] Move complete.")
                return True
            except Exception as exc:
                print("[ERROR] Move failed: {}".format(exc))
                return False
    else:
        print("\n[ACTION REQUIRED] Run one of these commands to fix the layout:\n")
        if src == Path("data/celeba/img_align_celeba/img_align_celeba"):
            print(
                "  # PowerShell\n"
                "  Move-Item 'data\\celeba\\img_align_celeba\\img_align_celeba\\*' "
                "'data\\celeba\\img_align_celeba\\'\n"
                "  Remove-Item 'data\\celeba\\img_align_celeba\\img_align_celeba' -Force\n\n"
                "  # Or re-run this script with --fix flag:\n"
                "  python scripts/prepare_celeba.py --fix"
            )
        else:
            print(
                "  # PowerShell\n"
                "  New-Item -ItemType Directory -Force '{}'\n"
                "  Move-Item '{}' '{}'\n\n"
                "  # Or re-run this script with --fix flag:\n"
                "  python scripts/prepare_celeba.py --fix".format(
                    TARGET_DIR.parent, src, TARGET_DIR
                )
            )
        print("=" * 60)
        return False


# ---------------------------------------------------------------------------
# Main logic
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Phase 0.5 -- CelebA dataset preparation helper."
    )
    parser.add_argument(
        "--root",
        default=".",
        help="Project root directory (default: current directory).",
    )
    parser.add_argument(
        "--fix",
        action="store_true",
        help="Automatically fix simple layout mismatches (safe moves only).",
    )
    args = parser.parse_args()

    # Change to project root so relative paths are consistent
    root = Path(args.root).resolve()
    os.chdir(root)
    print("\n[PREPARE] Working directory: {}".format(root))
    print("[PREPARE] Target dataset folder: {}\n".format(TARGET_DIR))

    # ------------------------------------------------------------------
    # Step 1 -- Check if target already has images
    # ------------------------------------------------------------------
    n_target = count_images(TARGET_DIR)
    if n_target > 0:
        print("[OK] Target folder already populated: {}".format(TARGET_DIR))
        print("[OK] Total images found: {:,}".format(n_target))
        print("\n[RESULT] Dataset root accepted: {}".format(TARGET_DIR))
        print("[RESULT] Use this path with dataset.py:")
        print("  python dataset.py --data_root data/celeba --max_images 64")
        print("\n[STATUS] PASS -- dataset ready for Phase 1.")
        sys.exit(0)

    # ------------------------------------------------------------------
    # Step 2 -- Check for zip files and extract
    # ------------------------------------------------------------------
    zip_path = find_zip()
    if zip_path:
        print("[ZIP] Found zip at: {}".format(zip_path))
        extract_dest = TARGET_DIR.parent  # extract into data/celeba/
        ok = extract_zip(zip_path, extract_dest)
        if ok:
            # After extraction, look for the images in the standard places
            n_target = count_images(TARGET_DIR)
            if n_target == 0:
                # Kaggle sometimes extracts img_align_celeba.zip into
                # data/celeba/img_align_celeba/ -- check sub-zip
                sub_zip = extract_dest / "img_align_celeba.zip"
                if sub_zip.is_file():
                    print("[ZIP] Found nested zip: {}".format(sub_zip))
                    extract_zip(sub_zip, extract_dest)
                    n_target = count_images(TARGET_DIR)
    else:
        print("[ZIP] No zip file found in candidate locations.")

    # ------------------------------------------------------------------
    # Step 3 -- Check alternative layouts
    # ------------------------------------------------------------------
    n_target = count_images(TARGET_DIR)
    if n_target == 0:
        found_dir, n_found = find_existing_layout()
        if found_dir and n_found > 0:
            moved = move_to_target(found_dir, fix=args.fix)
            if moved:
                n_target = count_images(TARGET_DIR)

    # ------------------------------------------------------------------
    # Step 4 -- Final status report
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print("PREPARE_CELEBA REPORT")
    print("=" * 60)

    n_final = count_images(TARGET_DIR)
    target_exists = TARGET_DIR.is_dir()

    print("Target folder exists : {} -- {}".format("YES" if target_exists else "NO", TARGET_DIR))
    print("Images in target     : {:,}".format(n_final))
    print("Zip found/extracted  : {}".format("YES -- " + str(zip_path) if zip_path else "NO"))

    if n_final > 0:
        print("\n[RESULT] Dataset root accepted: {}".format(TARGET_DIR))
        print("[RESULT] Total image count    : {:,}".format(n_final))
        print("\n[NEXT] Run Phase 1 smoke test:")
        print("  python dataset.py --data_root data/celeba --max_images 64")
        print("\n[STATUS] PASS -- dataset ready for Phase 1.")
    else:
        print("\n[STATUS] BLOCKED -- no real CelebA images found.")
        print("\nManual steps required:")
        print("  Option A (Kaggle -- recommended):")
        print("    1. Get your Kaggle API token: https://www.kaggle.com/settings/account")
        print("    2. Place kaggle.json at: %USERPROFILE%\\.kaggle\\kaggle.json")
        print("    3. Run:")
        print("         pip install kaggle")
        print("         kaggle datasets download -d jessicali9530/celeba-dataset -p data/celeba --unzip")
        print("    4. If img_align_celeba.zip still exists inside data/celeba/, extract it:")
        print("         python scripts/prepare_celeba.py")
        print()
        print("  Option B (Manual download):")
        print("    1. Download CelebA aligned images from:")
        print("         https://www.kaggle.com/datasets/jessicali9530/celeba-dataset")
        print("    2. Place or extract so the final layout is:")
        print("         data/celeba/img_align_celeba/*.jpg")
        print()
        print("  After placing images, re-run this script:")
        print("    python scripts/prepare_celeba.py")
        print("=" * 60)
        sys.exit(1)  # non-zero exit so CI/automated checks detect BLOCKED


if __name__ == "__main__":
    main()
