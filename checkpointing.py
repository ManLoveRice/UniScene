"""Epoch-boundary resume with atomic checkpoint replacement and exclusive run lock."""
from contextlib import contextmanager
from concurrent.futures import ThreadPoolExecutor
import copy
import json
from pathlib import Path
import fcntl
import os
import random
import tempfile
import time
import numpy as np
import torch


def rng_state():
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda']:
        if not torch.cuda.is_available() or len(state['cuda']) != torch.cuda.device_count():
            raise ValueError('Resume requires the recorded CUDA device count')
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def atomic_save(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix='.' + path.name)
    try:
        with os.fdopen(fd, 'wb') as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_directory(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def sync_directory(path):
    """Persist the directory entry after atomic replacement, not just file contents."""
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def atomic_link_checkpoint(source, destination):
    """Publish another name for an immutable checkpoint without serializing it twice.

    All subsequent checkpoint updates MUST replace files atomically, never overwrite
    their contents in place. Thus replacing latest cannot change an older best.
    Callers hold the run lock; source and destination reside on the same filesystem.
    """
    source, destination = Path(source), Path(destination)
    if source.is_symlink() or not source.is_file():
        raise ValueError(f'Checkpoint source must be a regular file: {source}')
    fd, temporary = tempfile.mkstemp(dir=destination.parent, prefix='.' + destination.name)
    os.close(fd)
    os.unlink(temporary)
    try:
        os.link(source, temporary, follow_symlinks=False)
        os.replace(temporary, destination)
        sync_directory(destination.parent)
    finally:
        Path(temporary).unlink(missing_ok=True)


@contextmanager
def run_lock(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with open(directory / '.run.lock', 'a+') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError('Another process owns this run') from exc
        try:
            yield
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def save_epoch(directory, state, improved):
    # Latest first: interrupted best replacement is repaired from this exact saved state on resume.
    atomic_save(Path(directory) / 'latest.pth', state)
    if improved:
        atomic_link_checkpoint(Path(directory) / 'latest.pth', Path(directory) / 'best.pth')


def cpu_snapshot(state):
    """Detach every tensor before training resumes; deepcopy preserves non-tensor state."""
    memo, visited = {}, set()
    tensor_bytes = 0

    def stage(value):
        nonlocal tensor_bytes
        if id(value) in visited:
            return
        visited.add(id(value))
        if isinstance(value, torch.Tensor):
            # copy=True is essential even for CPU optimizer scalars and RNG tensors.
            memo[id(value)] = value.detach().to(device='cpu', copy=True)
            tensor_bytes += value.numel() * value.element_size()
        elif isinstance(value, dict):
            for key, item in value.items():
                stage(key)
                stage(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                stage(item)

    stage(state)
    return copy.deepcopy(state, memo), tensor_bytes


class AsyncCheckpointWriter:
    """One immutable CPU snapshot at a time; exceptions propagate to the training loop.

    A completed epoch can train its successor while its snapshot reaches disk.
    The published latest is always a fully committed checkpoint. flush() is
    mandatory before final evaluation, normal exit, and exception reporting.
    """
    def __init__(self, directory):
        self.directory = Path(directory)
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix='checkpoint-writer')
        self.future = None
        self.closed = False
        self.last_committed_epoch = 0

    def check(self):
        if self.future is not None and self.future.done():
            self.future.result()

    def flush(self):
        return self.future.result() if self.future is not None else None

    def submit(self, state, improved, on_commit=None):
        if self.closed:
            raise RuntimeError('Checkpoint writer is closed')
        if not isinstance(state, dict) or type(state.get('epoch')) is not int or state['epoch'] <= 0:
            raise ValueError('Checkpoint requires a positive integer epoch')
        start = time.perf_counter()
        self.flush()  # Backpressure: never retain a second 5 GB snapshot.
        waited = time.perf_counter() - start
        stage_start = time.perf_counter()
        snapshot, tensor_bytes = cpu_snapshot(state)
        staged = time.perf_counter() - stage_start
        timing = dict(checkpoint_wait_seconds=waited, checkpoint_snapshot_seconds=staged,
                      checkpoint_pause_seconds=waited + staged, checkpoint_tensor_bytes=tensor_bytes)

        def write():
            try:
                write_start = time.perf_counter()
                save_epoch(self.directory, snapshot, improved)
                result = dict(timing, epoch=snapshot['epoch'],
                              checkpoint_write_seconds=time.perf_counter() - write_start,
                              checkpoint_seconds=time.perf_counter() - start)
                self.last_committed_epoch = snapshot['epoch']
                if on_commit is not None:
                    on_commit(result)
                return result
            finally:
                # Release large buffers before Future.result() unblocks the next submission.
                snapshot.clear()

        self.future = self.executor.submit(write)
        return timing

    def close(self):
        if self.closed:
            return
        try:
            self.flush()
        finally:
            self.executor.shutdown(wait=True)
            self.closed = True


class SyncCheckpointWriter:
    """Commit on the training thread; no snapshot or overlapping feature reads."""
    def __init__(self, directory):
        self.directory = Path(directory)
        self.last_committed_epoch = 0
        self.closed = False

    def check(self):
        pass

    def flush(self):
        pass

    def submit(self, state, improved, on_commit=None):
        if self.closed:
            raise RuntimeError('Checkpoint writer is closed')
        if not isinstance(state, dict) or type(state.get('epoch')) is not int or state['epoch'] <= 0:
            raise ValueError('Checkpoint requires a positive integer epoch')
        start = time.perf_counter()
        save_epoch(self.directory, state, improved)
        elapsed = time.perf_counter() - start
        self.last_committed_epoch = state['epoch']
        timing = dict(epoch=state['epoch'], checkpoint_io='sync_atomic_hardlink',
                      checkpoint_seconds=elapsed, checkpoint_write_seconds=elapsed,
                      checkpoint_pause_seconds=elapsed, checkpoint_wait_seconds=0.0,
                      checkpoint_snapshot_seconds=0.0)
        if on_commit is not None:
            on_commit(timing)
        return timing

    def close(self):
        self.closed = True


def compatible_protocol(saved, current, directory):
    """Allow only an explicitly recorded I/O-only code transition for this run."""
    if saved == current:
        return True
    path = Path(directory) / 'checkpoint_io_migration.json'
    if not path.is_file():
        return False
    migration = json.loads(path.read_text())
    if (saved.get('code_sha256') != migration.get('from_code_sha256') or
        current.get('code_sha256') != migration.get('to_code_sha256') or
        saved.get('checkpoint_io') != 'async_snapshot_atomic_hardlink' or
        current.get('checkpoint_io') != 'sync_atomic_hardlink'):
        return False
    ignored = {'code_sha256', 'checkpoint_io'}
    return ({k: v for k, v in saved.items() if k not in ignored} ==
            {k: v for k, v in current.items() if k not in ignored})


def load_latest(directory, protocol):
    directory = Path(directory)
    state = torch.load(directory / 'latest.pth', map_location='cpu', weights_only=False)
    if not compatible_protocol(state['protocol'], protocol, directory):
        raise ValueError('Resume protocol/code/data/config mismatch; use a separate run')
    if state['best_epoch'] is not None:
        best = directory / 'best.pth'
        if state['best_epoch'] == state['epoch']:
            # Covers loss/crash during best.pth replacement without re-selection.
            atomic_link_checkpoint(directory / 'latest.pth', best)
        else:
            other = torch.load(best, map_location='cpu', weights_only=False)
            if not compatible_protocol(other['protocol'], protocol, directory) or other['epoch'] != state['best_epoch'] or other['best_score'] != state['best_score']:
                raise ValueError('best/latest pair inconsistent')
    return state


def load_model_weights(checkpoint_path, model):
    """Load a published model checkpoint without weakening state-dict checks."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    state = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    if not isinstance(state, dict) or 'model' not in state:
        raise ValueError(f'Checkpoint must contain a model state dict: {checkpoint_path}')
    model.load_state_dict(state['model'], strict=True)
    return state
