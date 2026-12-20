"""Private, authenticated step snapshots. A fresh worker restores logical state only."""

import fcntl
import hashlib
import hmac
import json
import os
import re
import secrets
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from rag.harness.settings import HarnessSettings


def _canonical(obj) -> bytes:
    return json.dumps(
        obj, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode()


def _atomic(path: Path, data: bytes):
    fd, name = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


def valid_id(value: str) -> str:
    if not re.fullmatch(r"[a-f0-9]{32}", value):
        raise ValueError("恢复任务需要 32 位小写十六进制 run_id")
    return value


class Checkpoint:
    def __init__(self, log_dir: Path, run_id: str, settings: HarnessSettings):
        self.root = log_dir / "harness" / "checkpoints"
        self.path = self.root / (valid_id(run_id) + ".snapshot")
        self.ttl = settings.sandbox.checkpoint_ttl_s
        self.limit = settings.sandbox.max_payload_mb * 1024**2
        self.created = time.time()
        self.settings = settings

    @contextmanager
    def lock(self):
        if not self.ttl:
            yield
            return
        self.root.mkdir(parents=True, mode=0o700, exist_ok=True)
        stat = self.root.lstat()
        if self.root.is_symlink() or stat.st_uid != os.getuid() or stat.st_mode & 0o077:
            raise PermissionError("快照目录应归当前用户所有且权限为 0700")
        # Lock a stable inode across atomic snapshot replacement.
        lock = self.path.with_suffix(".lock")
        fd = os.open(lock, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)
        with os.fdopen(fd, "wb") as f:
            try:
                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise ValueError("该任务正在运行或恢复") from exc
            key = self.root / ".key"
            with os.fdopen(
                os.open(key, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600), "r+b"
            ) as k:
                fcntl.flock(k, fcntl.LOCK_EX)
                self.secret = k.read()
                if not self.secret:
                    self.secret = secrets.token_bytes(32)
                    k.write(self.secret)
                    k.flush()
                    os.fsync(k.fileno())
            try:
                self._prune_expired()
                yield
            finally:
                if not self.path.exists():
                    lock.unlink(missing_ok=True)

    def _prune_expired(self):
        # Only delete our authenticated, expired snapshots. Don't touch an active run.
        for path in self.root.glob("*.snapshot"):
            if path == self.path or not re.fullmatch(r"[0-9a-f]{32}", path.stem):
                continue
            lock = path.with_suffix(".lock")
            try:
                fd = os.open(lock, os.O_RDWR | os.O_NOFOLLOW)
                with os.fdopen(fd, "rb") as f:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    if path.is_symlink() or path.stat().st_size > self.limit:
                        continue
                    data = path.read_bytes()
                    if not hmac.compare_digest(
                        data[:32], hmac.digest(self.secret, data[32:], "sha256")
                    ):
                        continue
                    state = json.loads(data[32:])
                    if state["run"] == path.stem and state["expires"] < time.time():
                        path.unlink()
                        lock.unlink(missing_ok=True)
            except (FileNotFoundError, BlockingIOError):
                continue

    def bind(self, endpoint: str | None, tools: list[dict]):
        # frozenset ordering is process-dependent. Normalize it before hashing.
        def normalize(value):
            if isinstance(value, frozenset):
                return sorted(value)
            if isinstance(value, dict):
                return {k: normalize(v) for k, v in value.items()}
            return value

        scope = [1, endpoint, normalize(self.settings.model_dump()), tools]
        self.scope = hashlib.sha256(_canonical(scope)).hexdigest()

    def save(self, **state):
        body = _canonical(
            {
                "run": self.path.stem,
                "scope": self.scope,
                "created": self.created,
                "expires": self.created + self.ttl,
                **state,
            }
        )
        if len(body) + 32 > self.limit:
            raise ValueError("任务快照超过容量上限")
        _atomic(self.path, hmac.digest(self.secret, body, "sha256") + body)

    def load(self):
        if not self.ttl:
            raise ValueError("请先配置 checkpoint_ttl_s 启用恢复")
        if (
            not self.path.is_file()
            or self.path.is_symlink()
            or self.path.stat().st_size > self.limit
        ):
            raise ValueError("任务快照不存在或不可用")
        data = self.path.read_bytes()
        tag, body = data[:32], data[32:]
        if not hmac.compare_digest(tag, hmac.digest(self.secret, body, "sha256")):
            raise ValueError("快照完整性校验失败")
        state = json.loads(body)
        if state["run"] != self.path.stem or state["scope"] != self.scope:
            raise ValueError("任务、服务地址、工具或策略已变化，请重新查询")
        self.created = state["created"]
        if time.time() - self.created > self.ttl:
            self.clear()
            raise ValueError("任务快照已过期")
        return state

    def clear(self):
        if self.ttl:
            self.path.unlink(missing_ok=True)
