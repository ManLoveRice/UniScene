"""Checkpoint-only tests; safe to run separately from an active experiment."""
import errno
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
import checkpointing as checkpoints


def state(epoch, best_epoch=None):
    return dict(epoch=epoch, best_epoch=epoch if best_epoch is None else best_epoch,
        best_score=(epoch if best_epoch is None else best_epoch) / 10,
        protocol={'fixture': 'checkpoint-io'}, model={'weight': torch.arange(16).float() + epoch},
        optimizer={'state': {0: {'step': torch.tensor(float(epoch)),
            'exp_avg': torch.full((16,), 0.1 * epoch), 'exp_avg_sq': torch.full((16,), 0.01 * epoch)}}},
        scheduler={'last_epoch': epoch}, rng=checkpoints.rng_state(), calibration_state={'mean': torch.tensor(0.2)})


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class CheckpointIOTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.latest, self.best = self.root/'latest.pth', self.root/'best.pth'

    def tearDown(self):
        self.temp.cleanup()

    def test_improvement_serializes_once_and_keeps_full_state(self):
        payload = state(1)
        with patch.object(checkpoints.torch, 'save', wraps=torch.save) as save:
            checkpoints.save_epoch(self.root, payload, True)
            self.assertEqual(save.call_count, 1)
        self.assertTrue(os.path.samefile(self.latest, self.best))
        self.assertEqual(sha(self.latest), sha(self.best))
        for path in (self.latest, self.best):
            loaded = torch.load(path, weights_only=False)
            self.assertEqual(set(loaded), set(payload))
            for key in ('exp_avg', 'exp_avg_sq', 'step'):
                torch.testing.assert_close(loaded['optimizer']['state'][0][key], payload['optimizer']['state'][0][key], rtol=0, atol=0)
            torch.testing.assert_close(loaded['model']['weight'], payload['model']['weight'], rtol=0, atol=0)

    def test_later_latest_does_not_change_old_best(self):
        checkpoints.save_epoch(self.root, state(1), True)
        previous = sha(self.best)
        checkpoints.save_epoch(self.root, state(2, best_epoch=1), False)
        self.assertFalse(os.path.samefile(self.latest, self.best))
        self.assertEqual(sha(self.best), previous)
        self.assertEqual(torch.load(self.best, weights_only=False)['epoch'], 1)
        self.assertEqual(torch.load(self.latest, weights_only=False)['epoch'], 2)
        resumed = checkpoints.load_latest(self.root, {'fixture': 'checkpoint-io'})
        self.assertEqual(resumed['epoch'], 2)
        self.assertEqual(sha(self.best), previous)

    def test_next_improvement_replaces_best_with_new_complete_state(self):
        checkpoints.save_epoch(self.root, state(1), True)
        checkpoints.save_epoch(self.root, state(2), True)
        self.assertTrue(os.path.samefile(self.latest, self.best))
        self.assertEqual(torch.load(self.best, weights_only=False)['epoch'], 2)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['best.pth', 'latest.pth'])

    def test_link_failure_preserves_old_best_and_resume_repairs(self):
        checkpoints.save_epoch(self.root, state(1), True)
        previous = sha(self.best)
        with patch.object(checkpoints.os, 'link', side_effect=OSError(errno.EXDEV, 'injected link failure')):
            with self.assertRaises(OSError): checkpoints.save_epoch(self.root, state(2), True)
        self.assertEqual(sha(self.best), previous)
        repaired = checkpoints.load_latest(self.root, {'fixture': 'checkpoint-io'})
        self.assertEqual(repaired['epoch'], 2)
        self.assertTrue(os.path.samefile(self.latest, self.best))
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['best.pth', 'latest.pth'])

    def test_best_replace_failure_preserves_best_and_cleans_temporary(self):
        checkpoints.save_epoch(self.root, state(1), True)
        previous = sha(self.best)
        replace = os.replace
        def fail_best(source, destination):
            if Path(destination) == self.best:
                raise OSError('injected best publication interruption')
            return replace(source, destination)
        with patch.object(checkpoints.os, 'replace', side_effect=fail_best):
            with self.assertRaises(OSError): checkpoints.save_epoch(self.root, state(2), True)
        self.assertEqual(sha(self.best), previous)
        self.assertEqual(torch.load(self.latest, weights_only=False)['epoch'], 2)
        self.assertEqual(sorted(p.name for p in self.root.iterdir()), ['best.pth', 'latest.pth'])

    def test_fsync_failure_before_replace_keeps_both_old_files(self):
        checkpoints.save_epoch(self.root, state(1), True)
        previous = sha(self.latest)
        with patch.object(checkpoints.os, 'fsync', side_effect=OSError('injected flush failure')):
            with self.assertRaises(OSError): checkpoints.save_epoch(self.root, state(2), True)
        self.assertEqual(sha(self.latest), previous)
        self.assertEqual(sha(self.best), previous)

    def test_symlink_source_is_rejected(self):
        checkpoints.save_epoch(self.root, state(1), True)
        alias = self.root/'alias.pth'
        alias.symlink_to(self.latest)
        previous = sha(self.best)
        with self.assertRaises(ValueError): checkpoints.atomic_link_checkpoint(alias, self.best)
        self.assertEqual(sha(self.best), previous)

    def test_repair_does_not_serialize_and_does_not_mutate_rng(self):
        checkpoints.atomic_save(self.latest, state(1))
        before = torch.get_rng_state().clone()
        with patch.object(checkpoints.torch, 'save', side_effect=AssertionError('Repair must not serialize')):
            checkpoints.load_latest(self.root, {'fixture': 'checkpoint-io'})
        torch.testing.assert_close(before, torch.get_rng_state(), rtol=0, atol=0)
        self.assertTrue(os.path.samefile(self.latest, self.best))

    def test_run_lock_rejects_another_writer(self):
        with checkpoints.run_lock(self.root):
            with self.assertRaises(RuntimeError):
                with checkpoints.run_lock(self.root):
                    pass

    def test_directory_sync_after_publication(self):
        with patch.object(checkpoints, 'sync_directory', wraps=checkpoints.sync_directory) as sync:
            checkpoints.save_epoch(self.root, state(1), True)
            self.assertEqual(sync.call_count, 2)


def benchmark():
    """Small CPU fixture; never read, link, or mutate real experiment checkpoints."""
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        payload = state(1)
        payload['fixture'] = torch.arange(16 * 1024 * 1024, dtype=torch.float32)
        start = time.perf_counter()
        checkpoints.atomic_save(root/'old_latest.pth', payload)
        checkpoints.atomic_save(root/'old_best.pth', payload)
        old_seconds = time.perf_counter() - start
        start = time.perf_counter()
        checkpoints.save_epoch(root, payload, True)
        new_seconds = time.perf_counter() - start
        start = time.perf_counter()
        checkpoints.atomic_link_checkpoint(root/'latest.pth', root/'best.pth')
        link_seconds = time.perf_counter() - start
        print(json.dumps(dict(scope='CPU synthetic 64 MiB fixture, same filesystem, not a full training benchmark',
            file_bytes=(root/'latest.pth').stat().st_size, old_two_serializations_seconds=old_seconds,
            one_serialization_and_link_seconds=new_seconds, link_only_seconds=link_seconds,
            byte_identical=sha(root/'old_latest.pth')==sha(root/'latest.pth'),
            independent_tensor_file_bytes=(root/'latest.pth').stat().st_size,
            best_and_latest_same_inode=os.path.samefile(root/'latest.pth', root/'best.pth')), indent=2))


if __name__ == '__main__':
    import sys
    if '--benchmark' in sys.argv:
        benchmark()
    else:
        unittest.main(verbosity=2)
