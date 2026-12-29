# Orca 独立工作区

在仓库根目录运行以下命令。每个工作区使用独立的本机 Linux 容器，SSH 仅监听 `127.0.0.1` 上的随机端口。Orca 在容器内的主检出旁创建 Git worktree。每个 worktree 通过 `scripts.setup` 建立自己的 `.venv`、安装 `.[test]` 并检查依赖。容器镜像预装了匹配的 Chromium。Windows 本地运行 setup 时可复用 Chrome 或 Edge。

## 本机准备

- 安装 Python 3.10+、Git、OpenSSH 客户端、GitHub CLI 和 Orca，启动 Docker 的 Linux 引擎。
- 准备已有的 SSH 身份和对应的 `.pub` 文件。默认使用 `~/.ssh/id_ed25519`，可用 `ORCA_SSH_IDENTITY` 指向其他路径。加密的私钥需要先载入 SSH agent。
- 用 `gh auth status` 确认 GitHub 账号有自己的可写 fork。默认推送到当前账号下的 `doubao2api`，其他仓库用 `ORCA_GITHUB_FORK` 指定 `owner/repo`。拉取地址和分支默认取自 `docker-state.json`，可通过 `ORCA_DOCKER_REPO` 和 `ORCA_DOCKER_REF` 指向包含此配置的 GitHub HTTPS 仓库及分支。
- 准备可登录 Claude Code 的账号。仅对可信代码使用此环境。容器中的进程可以使用已登录的 Claude 和 Git 凭据。

## 一次性构建和登录

先检查静态配置，再构建本地镜像。构建需要下载镜像、CLI 及浏览器。

```powershell
orca vm recipe doctor docker-ssh --json
python scripts/orca-vm/workspace.py base
```

启动临时登录容器，在自己的终端运行它输出的 `docker exec -it` 命令。按 Claude 的提示在浏览器中完成授权。不要将授权码、令牌或主机上的配置目录复制到仓库。

```powershell
python scripts/orca-vm/workspace.py login-start
```

登录成功后再执行以下命令。它检查 `claude auth status`，生成仅供本机使用的认证镜像，并删除登录容器。**认证镜像包含登录状态，切勿推送、导出或分享。** 镜像 ID 保存在 Git 公共目录内的 `doubao2api-orca.json`，由同一仓库的各 worktree 共用。

```powershell
python scripts/orca-vm/workspace.py login-finish
```

放弃登录时运行 `python scripts/orca-vm/workspace.py login-cancel`。Claude 登录过期后重复登录步骤，再创建新工作区。更新镜像时同步修改 `constraints.txt` 与 `image/Dockerfile` 中的 Playwright 版本，重新构建并登录。

## 验证和使用

`--provision` 会实际创建、检查、销毁一个容器。只有主检出包含这份 `orca.yaml` 时，Orca 的 **Run on** 菜单才会出现 **Docker SSH (Claude)**。

```powershell
orca vm recipe doctor docker-ssh --provision --json
```

进入工作区终端后执行以下命令。镜像中的 Orca CLI 名为 `orca-ide`。默认测试不使用在线账号。

```bash
orca-ide vm env doctor --run-setup --json
.venv/bin/python -m pytest
```

暂停会停止容器，恢复会保留工作区和主机密钥，重新读取 SSH 端口并刷新 Git 登录。GitHub 令牌来自 `GH_TOKEN`、`GITHUB_TOKEN` 或本机 `gh auth token`，通过单次 `docker exec` 传入。Git 在内存中缓存 8 小时，超时后可暂停再恢复。删除工作区会移除容器，**请先推送需要保留的提交**。
