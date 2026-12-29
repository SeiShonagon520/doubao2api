#!/usr/bin/env bash
set -euo pipefail
repo=$1 ref=$2 root=$3 push_url=$4
export GIT_TERMINAL_PROMPT=0
test -n "$GH_TOKEN"

if [[ ! -d "$root/.git" ]]; then
    helper=$(mktemp)
    trap 'rm -f "$helper"' EXIT
    cat > "$helper" <<'ASKPASS'
#!/bin/sh
case "$1" in
    *Username*) printf '%s\n' x-access-token ;;
    *Password*) printf '%s\n' "$GH_TOKEN" ;;
    *) exit 1 ;;
esac
ASKPASS
    chmod 700 "$helper"
    GIT_ASKPASS="$helper" git clone --branch "$ref" -- "$repo" "$root"
    git -C "$root" config --local user.name "$GIT_AUTHOR_NAME"
    git -C "$root" config --local user.email "$GIT_AUTHOR_EMAIL"
fi

# SSH sessions don't inherit docker exec's environment. Keep Git auth in memory
# and repopulate it on wake without touching any worktree's HEAD or changes.
token=$GH_TOKEN
unset GH_TOKEN
cd "$root"
git remote set-url --push origin "$push_url"
git config --local credential.useHttpPath true
git config --local credential.helper 'cache --timeout=28800'
printf 'url=%s\nusername=x-access-token\npassword=%s\n\n' "$push_url" "$token" |
    git credential-cache --timeout=28800 store
