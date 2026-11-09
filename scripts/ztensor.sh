#!/usr/bin/env bash
set -euo pipefail

die() {
    echo "$*" >&2
    exit 1
}

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
submodule=third_party/ztensor

case "${1:-}" in
    sync)
        [[ $# == 1 ]] || die "Usage: $0 sync"
        pin=$(git rev-parse --verify ":$submodule")
        if [[ -e "$submodule/.git" ]]; then
            head=$(git -C "$submodule" rev-parse --verify HEAD)
            [[ "$head" != "$pin" ]] || exit 0

            changes=$(git -C "$submodule" status --porcelain --untracked-files=normal)
            [[ -z "$changes" ]] || die "Commit or stash changes in $submodule before syncing."
            unreferenced=$(git -C "$submodule" rev-list -n 1 HEAD --not --branches --remotes --tags)
            [[ -z "$unreferenced" ]] || die "Create a branch at HEAD in $submodule to preserve your commits, then retry sync."
        fi
        git submodule update --init --checkout -- "$submodule"
        ;;
    push)
        [[ $# == 2 || $# == 3 ]] || die "Usage: $0 push <topic-branch> [remote-or-path]"
        branch=$2
        remote=${3:-origin}
        git check-ref-format "refs/heads/$branch" || die "Invalid branch name: $branch"
        [[ -e "$submodule/.git" ]] || die "Run '$0 sync' to initialize ztensor first."
        git -C "$submodule" push -- "$remote" "HEAD:refs/heads/$branch"
        ;;
    *)
        die "Usage: $0 sync | push <topic-branch> [remote-or-path]"
        ;;
esac
