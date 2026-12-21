#!/usr/bin/env bash
# Copy the reviewed, unpacked bundle into a clean, existing GitHub Desktop clone.
# This script does not stage, commit, push, or modify any Git settings.
set -euo pipefail
source_dir="$(cd "$(dirname "$0")/.." && pwd -P)"
cd "$(git rev-parse --show-toplevel)"
case "$(git remote get-url origin)" in
  *github.com/ahuang-98/amazon-review-test|*github.com/ahuang-98/amazon-review-test.git|*github.com:ahuang-98/amazon-review-test.git) ;;
  *) echo "Open a terminal from the ahuang-98/amazon-review-test repository." >&2; exit 1 ;;
esac
branch=$(git branch --show-current)
if [[ "$branch" == "main" || "$branch" == "master" || -z "$branch" ]]; then
  echo "Create and select a new branch in GitHub Desktop first." >&2
  exit 1
fi
if [[ -n "$(git status --porcelain | grep -vE '^\?\? (.+/)?\.DS_Store$' || true)" ]]; then
  echo "Save unrelated changes before importing. No files copied." >&2
  exit 1
fi
if [[ ! -f "$source_dir/reports/Andrew_Huang_STAT5293_Final_Report.pdf" ]]; then
  echo "Use the complete GitHub ZIP after finish.sh." >&2
  exit 1
fi
# Refuse to replace new work in a source file. Existing README and Makefile
# revisions remain available in the previous commit on the original branch.
while IFS= read -r path; do
  if [[ -f "$path" ]] && ! cmp -s "$source_dir/$path" "$path"; then
    case "$path" in
      README.md|Makefile) continue ;;
      train.py|evaluate.py)
        if ! grep -Eq '^[[:space:]]*[^#[:space:]]' "$path"; then continue; fi ;;
    esac
    echo "Existing edits in $path. Compare the two copies before merging manually." >&2
    exit 1
  fi
done < "$source_dir/scripts/source_files.txt"
if [[ -e reports ]]; then echo "Existing reports folder. Compare it manually first." >&2; exit 1; fi
while IFS= read -r path; do
  mkdir -p "$(dirname "$path")"
  cp -p "$source_dir/$path" "$path"
done < "$source_dir/scripts/source_files.txt"
cp -R "$source_dir/reports" .
git status --short
echo "Ready to review on $branch. No files committed or pushed."
