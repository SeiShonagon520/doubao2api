#!/usr/bin/env bash
set -euo pipefail

test -n "$ORCA_SSH_PUBLIC_KEY"
install -d -o orca -g orca -m 700 /workspace/.ssh
install -o orca -g orca -m 600 /dev/null /workspace/.ssh/authorized_keys
printf '%s\n' "$ORCA_SSH_PUBLIC_KEY" > /workspace/.ssh/authorized_keys
# These keys exist only in a workspace container and survive stop/start.
ssh-keygen -A >&2
exec /usr/sbin/sshd -D -e \
    -o HostKey=/etc/ssh/ssh_host_ed25519_key \
    -o PermitRootLogin=no -o AllowUsers=orca -o AuthenticationMethods=publickey \
    -o 'SetEnv=PLAYWRIGHT_BROWSERS_PATH=/ms-playwright DOUBAO_HEADLESS=true DOUBAO_AUTO_OPEN=false'
