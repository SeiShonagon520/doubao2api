"""Exercise Docker lifecycle boundaries without Docker, accounts or network."""

import importlib.util
import json
from pathlib import Path
from unittest.mock import Mock, call

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts" / "orca-vm"


@pytest.fixture
def vm(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("workspace", SCRIPTS / "workspace.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.KNOWN = tmp_path / "known_hosts"
    module.docker = Mock()
    module.run = Mock()
    module.github = Mock(return_value=("https://github.com/example/doubao2api.git", {}))
    identity = tmp_path / "identity"
    identity.touch()
    identity.with_suffix(".pub").write_text("ssh-ed25519 public\n")
    monkeypatch.setenv("ORCA_SSH_IDENTITY", str(identity))
    return module


def config():
    return {
        **json.loads((SCRIPTS / "docker-state.json").read_text()),
        "snapshotId": "auth",
        "authSourceSnapshotId": "base",
    }


def test_version_matches_browser_image():
    pin = (SCRIPTS / "constraints.txt").read_text().split("playwright==")[1].strip()
    assert f"playwright/python:v{pin}-" in (SCRIPTS / "image" / "Dockerfile").read_text()


def test_keys_are_independent_across_resume_port_reuse_and_late_destroy(vm):
    other = b"example.org ssh-ed25519 unchanged\r\n"
    vm.KNOWN.write_bytes(other)
    first = vm.host_record(5000, "ssh-ed25519 first", "one")
    second = vm.host_record(5001, "ssh-ed25519 second", "two")
    vm.update_hosts("one", first)
    vm.update_hosts("two", second)
    assert vm.KNOWN.read_bytes() == other + first + second
    moved = vm.host_record(5002, "ssh-ed25519 first", "one")
    vm.update_hosts("one", moved)
    replacement = vm.host_record(5002, "ssh-ed25519 replacement", "three")
    vm.update_hosts("three", replacement)
    vm.update_hosts("one", previous=moved)
    assert vm.KNOWN.read_bytes() == other + second + replacement
    vm.update_hosts("three", previous=replacement)
    vm.update_hosts("two", previous=second)
    assert vm.KNOWN.read_bytes() == other


def test_unfinished_create_can_be_destroyed_without_recipe_result(vm):
    vm.docker.side_effect = ["cid", "", ""]
    payload = {"instanceId": "vm-test"}
    assert vm.lifecycle("destroy", {}, payload) == {}
    assert f"label={vm.LABEL}=vm-test" in vm.docker.call_args_list[0].args
    assert vm.docker.call_args_list[1] == call("rm", "-f", "cid")
    assert vm.lifecycle("destroy", {}, payload) == {}
    assert vm.docker.call_count == 3


def test_wrong_instance_never_removed(vm):
    vm.docker.return_value = "other"
    payload = {"instanceId": "vm-test", "recipeResult": {"userData": {"resourceId": "cid"}}}
    with pytest.raises(RuntimeError, match="does not match"):
        vm.lifecycle("destroy", {}, payload)
    assert vm.docker.call_count == 1


def test_create_validates_ssh_and_does_not_put_credentials_in_result(vm):
    vm.docker.side_effect = [json.dumps([vm.ENTRYPOINT]), "cid", "cid", ""]
    vm.endpoint = Mock(return_value=(4567, "ssh-ed25519 test"))
    result = vm.start("", "name", "id", config(), {})
    assert result["schemaVersion"] == 1
    assert result["connection"]["type"] == "ssh"
    target = result["connection"]["target"]
    assert target["host"] == "127.0.0.1" and target["port"] == 4567
    assert target["identitiesOnly"]
    assert set(result["userData"]) == {"resourceId", "hostKey", "port"}
    assert "127.0.0.1::22" in vm.docker.call_args_list[1].args
    assert "GH_TOKEN" not in vm.docker.call_args_list[1].args
    assert "GH_TOKEN" in vm.docker.call_args_list[-1].args
    assert "StrictHostKeyChecking=yes" in vm.run.call_args.args
    assert "claude auth status" in vm.run.call_args.args[-1]


def test_ssh_failure_cleans_up_only_new_container(vm):
    vm.docker.side_effect = [json.dumps([vm.ENTRYPOINT]), "cid", "cid", "", ""]
    vm.endpoint = Mock(return_value=(4567, "ssh-ed25519 test"))
    vm.run.side_effect = RuntimeError("ssh failed")
    with pytest.raises(RuntimeError, match="ssh failed"):
        vm.start("", "name", "id", config(), {})
    assert vm.docker.call_args == call("rm", "-f", "cid")
    assert vm.KNOWN.read_bytes() == b""


def test_resume_rejects_changed_host_key_without_removing_workspace(vm):
    vm.docker.return_value = "true"
    vm.endpoint = Mock(return_value=(4567, "ssh-ed25519 unexpected"))
    with pytest.raises(RuntimeError, match="Host key changed"):
        vm.start("cid", "name", "id", config(), {"hostKey": "ssh-ed25519 original"})
    assert vm.docker.call_count == 1
    vm.run.assert_not_called()


def test_cannot_commit_signed_out_image(vm, tmp_path):
    vm.docker.side_effect = ["cid", "base", RuntimeError("signed out")]
    local = tmp_path / "local.json"
    with pytest.raises(RuntimeError, match="signed out"):
        vm.image_step("login-finish", config(), local)
    assert vm.docker.call_args.args[-3:] == ("claude", "auth", "status")
    assert not local.exists()
