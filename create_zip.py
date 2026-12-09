"""
Script to create a clean zip archive of the GD-Evaluation project.
Automatically excludes .venv, .git, __pycache__, and existing zip files.
"""

import os
import sys
import zipfile
from pathlib import Path

def make_archive(output_filename="GD-Evaluation-Submission.zip"):
    root_dir = Path(__file__).resolve().parent
    output_path = root_dir / output_filename
    
    # Folders and patterns to strictly exclude
    EXCLUDED_DIRS = {".venv", ".git", "__pycache__", ".pytest_cache", ".idea", ".vscode"}
    EXCLUDED_EXTENSIONS = {".pyc", ".pyo", ".pyd"}
    
    print(f"Creating archive: {output_filename}...")
    files_added = 0
    total_uncompressed_bytes = 0

    with zipfile.ZipFile(output_path, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zipf:
        for root, dirs, files in os.walk(root_dir):
            rel_root = Path(root).relative_to(root_dir)
            
            # Prune excluded directories in-place so os.walk doesn't descend into them
            dirs[:] = [d for d in dirs if d not in EXCLUDED_DIRS]
            
            # Skip if current root is inside any excluded dir
            if any(part in EXCLUDED_DIRS for part in rel_root.parts):
                continue
                
            for file in files:
                # Exclude output zip itself and existing zip files
                if file.endswith(".zip") or file == output_filename:
                    continue
                # Exclude byte-compiled files
                if any(file.endswith(ext) for ext in EXCLUDED_EXTENSIONS):
                    continue
                    
                file_path = Path(root) / file
                archive_name = rel_root / file
                
                try:
                    file_size = file_path.stat().st_size
                    total_uncompressed_bytes += file_size
                    zipf.write(file_path, arcname=str(archive_name))
                    files_added += 1
                except Exception as e:
                    print(f"  Warning: Skipped {file_path}: {e}")

    zip_size_mb = output_path.stat().st_size / (1024 * 1024)
    orig_size_mb = total_uncompressed_bytes / (1024 * 1024)
    print(f"\nDone! Successfully created '{output_filename}'")
    print(f"  - Total files included: {files_added}")
    print(f"  - Original size: {orig_size_mb:.2f} MB")
    print(f"  - Compressed ZIP size: {zip_size_mb:.2f} MB")
    print(f"  - Excluded: .venv (5.2 GB), .git, __pycache__, and existing .zip files.")

if __name__ == "__main__":
    out_name = sys.argv[1] if len(sys.argv) > 1 else "GD-Evaluation-Submission.zip"
    make_archive(out_name)
