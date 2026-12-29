"""Local Docker lifecycle for Orca's schema-v1 SSH workspaces."""

import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ENTRYPOINT = "/usr/local/bin/orca-docker-ssh-entrypoint"
LABEL = "dev.orca.doubao2api.instance"
LOGIN = "orca"
HOST = "127.0.0.1"
KNOWN = Path.home() / ".ssh" / "known_hosts"


def run(*args, env=None, progress=False):
    result = subprocess.run(
        args,
        stdin=subprocess.DEVNULL,
        stdout=sys.stderr if progress else subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=env,
    )
    if result.returncode:
        raise RuntimeError(f"{' '.join(args[:2])} failed (exit {result.returncode})")
    return (result.stdout or "").strip()


def docker(*args, **kwargs):
    return run("docker", *args, **kwargs)


def settings():
    config = json.loads((HERE / "docker-state.json").read_text(encoding="utf-8"))
    common = Path(run("git", "rev-parse", "--path-format=absolute", "--git-common-dir"))
    local = common / "doubao2api-orca.json"
    if local.exists():
        config.update(json.loads(local.read_text(encoding="utf-8")))
    for key, name in (
        ("repoUrl", "ORCA_DOCKER_REPO"),
        ("repoRef", "ORCA_DOCKER_REF"),
        ("snapshotId", "ORCA_DOCKER_IMAGE"),
    ):
        config[key] = os.environ.get(name) or config[key]
    return config, local


def image_step(action, config, local):
    name = config["baseName"]
    auth = name + "-login"
    if action == "base":
        docker("build", "--tag", name + ":base", str(HERE / "image"), progress=True)
        image = docker("image", "inspect", "--format", "{{.Id}}", name + ":base")
        state = {"snapshotId": image, "authSourceSnapshotId": ""}
    elif action == "login-start":
        base = config["authSourceSnapshotId"] or config["snapshotId"]
        if not base:
            raise RuntimeError("Run the base step first.")
        cid = docker(
            "create",
            "--pull=never",
            "--name",
            auth,
            "--label",
            LABEL + "=login",
            "--entrypoint",
            "/bin/sleep",
            base,
            "infinity",
        )
        try:
            docker("start", cid)
        except BaseException:
            docker("rm", "-f", cid)
            raise
        return {"login": f"docker exec -it -u orca {auth} claude auth login --claudeai"}
    else:
        cid = find_container(auth, "login")
        if not cid:
            raise RuntimeError("No login container. Run login-start first.")
        if action == "login-cancel":
            docker("rm", "-f", cid)
            return {}
        base = docker("inspect", "--format", "{{.Image}}", cid)
        if base != (config["authSourceSnapshotId"] or config["snapshotId"]):
            raise RuntimeError("Base image changed. Run login-cancel, then login-start.")
        # Never include a running SSH server or any of its host keys in this image.
        docker("exec", "-u", LOGIN, cid, "claude", "auth", "status")
        docker("exec", cid, "bash", "-ec", "! compgen -G '/etc/ssh/ssh_host_*'")
        image = docker("commit", "--change", f'ENTRYPOINT ["{ENTRYPOINT}"]', "--change", "CMD []", cid, name + ":auth")
        state = {"snapshotId": image, "authSourceSnapshotId": base}
        docker("rm", "-f", cid)
    local.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")
    return state


def find_container(name, instance):
    # Check both name and ownership label before operating on any container.
    return docker("ps", "-aq", "--no-trunc", "--filter", f"name=^/{name}$", "--filter", f"label={LABEL}={instance}")


def github(repo):
    if not re.fullmatch(r"https://github\.com/[\w.-]+/doubao2api\.git", repo):
        raise ValueError("Expected a credential-free GitHub HTTPS URL for doubao2api.")
    token = os.getenv("GH_TOKEN") or os.getenv("GITHUB_TOKEN") or run("gh", "auth", "token", "--hostname", "github.com")
    if not token:
        raise RuntimeError("Sign in to GitHub CLI on the desktop first.")
    env = dict(os.environ, GH_TOKEN=token, GH_PROMPT_DISABLED="1", GH_HOST="github.com")
    account = json.loads(run("gh", "api", "user", "--jq", "{login,id}", env=env))
    login = account["login"]
    fork = os.getenv("ORCA_GITHUB_FORK") or f"{login}/doubao2api"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", fork):
        raise ValueError("Set ORCA_GITHUB_FORK to owner/repository.")
    writable = run("gh", "api", "repos/" + fork, "--jq", ".permissions.push", env=env)
    if writable != "true":
        raise RuntimeError(f"GitHub CLI needs write access to {fork}.")
    env["GIT_AUTHOR_NAME"] = login
    env["GIT_AUTHOR_EMAIL"] = f"{account['id']}+{login}@users.noreply.github.com"
    return f"https://github.com/{fork}.git", env


def host_record(port, key, cid):
    return f"[{HOST}]:{port} {key} orca-doubao2api-{cid}\n".encode()


def update_hosts(cid, record=None, previous=None):
    """Serialize concurrent updates. Only change our own line or a verified reused endpoint."""
    if not record and not KNOWN.exists():
        return
    KNOWN.parent.mkdir(mode=0o700, exist_ok=True)
    with KNOWN.open("a+b") as file:
        file.seek(0)
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(file.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(file, fcntl.LOCK_EX)
        lines = file.readlines()
        marker = f" orca-doubao2api-{cid}".encode()
        kept = []
        for line in lines:
            if line.rstrip().endswith(marker) and (previous is None or line == previous):
                continue
            if record and line.split(maxsplit=1)[:1] == record.split(maxsplit=1)[:1]:
                continue
            kept.append(line)
        if record:
            if kept and not kept[-1].endswith(b"\n"):
                kept[-1] += b"\n"
            kept.append(record)
        if kept != lines:
            file.seek(0)
            file.truncate()
            file.writelines(kept)
            file.flush()


def endpoint(cid):
    for _ in range(60):
        if docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
            docker("logs", "--tail", "30", cid, progress=True)
            raise RuntimeError("Workspace exited before sshd started.")
        key = docker(
            "exec", cid, "bash", "-c", "if test -s /run/sshd.pid; then cat /etc/ssh/ssh_host_ed25519_key.pub; fi"
        )
        if key:
            port = docker("port", cid, "22/tcp")
            if not re.fullmatch(r"127\.0\.0\.1:[0-9]+", port) or not key.startswith("ssh-ed25519 "):
                raise RuntimeError("Unexpected Docker port or host public key.")
            return int(port.split(":")[1]), " ".join(key.split()[:2])
        time.sleep(0.25)
    raise RuntimeError("Timed out waiting for sshd.")


def start(cid, name, instance, config, previous):
    identity = Path(os.getenv("ORCA_SSH_IDENTITY") or "~/.ssh/id_ed25519").expanduser().resolve()
    if not identity.is_file():
        raise RuntimeError("Point ORCA_SSH_IDENTITY at an existing SSH identity with a .pub file.")
    public = Path(str(identity) + ".pub").read_text(encoding="utf-8").strip()
    if "\n" in public or not public.startswith(("ssh-", "ecdsa-", "sk-")):
        raise ValueError("Expected a single SSH public key.")
    created = not cid
    if created:
        image = config["snapshotId"]
        if not image or not config["authSourceSnapshotId"]:
            raise RuntimeError("Run base, login-start and login-finish before creating a workspace.")
        if json.loads(docker("image", "inspect", "--format", "{{json .Config.Entrypoint}}", image)) != [ENTRYPOINT]:
            raise RuntimeError("The authenticated image must start sshd. Rebuild the auth snapshot.")
    push_url, env = github(config["repoUrl"])
    if created:
        cid = docker(
            "create",
            "--pull=never",
            "--name",
            name,
            "--label",
            f"{LABEL}={instance}",
            "-p",
            "127.0.0.1::22",
            "-e",
            "ORCA_SSH_PUBLIC_KEY",
            image,
            env=dict(os.environ, ORCA_SSH_PUBLIC_KEY=public),
        )
    try:
        if created or docker("inspect", "-f", "{{.State.Running}}", cid) != "true":
            docker("start", cid)
        port, key = endpoint(cid)
        if previous.get("hostKey", key) != key:
            raise RuntimeError("Host key changed for an existing workspace.")
        update_hosts(cid, host_record(port, key, cid))
        root = config["projectRoot"]
        docker(
            "exec",
            "-u",
            LOGIN,
            "-e",
            "GH_TOKEN",
            "-e",
            "GIT_AUTHOR_NAME",
            "-e",
            "GIT_AUTHOR_EMAIL",
            cid,
            "orca-checkout",
            config["repoUrl"],
            config["repoRef"],
            root,
            push_url,
            env=env,
        )
        run(
            "ssh",
            "-i",
            str(identity),
            "-p",
            str(port),
            "-o",
            "BatchMode=yes",
            "-o",
            "StrictHostKeyChecking=yes",
            "-o",
            "IdentitiesOnly=yes",
            "-o",
            "UpdateHostKeys=no",
            "-o",
            "ConnectTimeout=10",
            f"{LOGIN}@{HOST}",
            f"cd {shlex.quote(root)} && git rev-parse --show-toplevel && claude auth status >/dev/null",
        )
        target = {
            "label": name,
            "host": HOST,
            "port": port,
            "username": LOGIN,
            "identityFile": str(identity),
            "identitiesOnly": True,
        }
        return {
            "schemaVersion": 1,
            "connection": {"type": "ssh", "projectRoot": root, "target": target},
            "userData": {"resourceId": cid, "hostKey": key, "port": port},
        }
    except BaseException:
        if created:
            docker("rm", "-f", cid)
            update_hosts(cid)
        raise


def lifecycle(action, config, payload):
    instance = payload.get("instanceId") or os.getenv("ORCA_VM_INSTANCE_ID")
    if not instance or instance == "login" or not re.fullmatch(r"[\w.-]+", instance):
        raise ValueError("Missing or invalid Orca instance ID.")
    name = "orca-doubao2api-" + hashlib.sha256(instance.encode()).hexdigest()[:24]
    cid = find_container(name, instance)
    data = (payload.get("recipeResult") or {}).get("userData") or {}
    if cid and data.get("resourceId", cid) != cid:
        raise RuntimeError("Container ID does not match this Orca instance.")
    if action == "destroy":
        if cid:
            docker("rm", "-f", cid)
        old = data.get("resourceId") or cid
        if old:
            previous = host_record(data["port"], data["hostKey"], old) if data.get("hostKey") else None
            update_hosts(old, previous=previous)
        return {}
    if action != "create" and not cid:
        raise RuntimeError(f"No container for {instance}.")
    if action == "suspend":
        docker("stop", cid)
        return {}
    return start(cid, name, instance, config, data)


def main(action):
    config, local = settings()
    endpoint_url = os.environ.get("DOCKER_HOST") or docker("context", "inspect", "-f", "{{.Endpoints.docker.Host}}")
    if not endpoint_url.startswith(("npipe://", "unix://")):
        raise ValueError("Select a local Docker engine before running this recipe.")
    if action in ("base", "login-start", "login-finish", "login-cancel"):
        return image_step(action, config, local)
    if action not in ("create", "suspend", "resume", "destroy"):
        raise ValueError("Expected a Docker image step or an Orca lifecycle action.")
    return lifecycle(action, config, {} if action == "create" else json.load(sys.stdin))


if __name__ == "__main__":
    try:
        print(json.dumps(main(sys.argv[1])))
    except (IndexError, KeyError, OSError, RuntimeError, ValueError) as exc:
        sys.exit(f"Orca Docker workspace: {exc}")
