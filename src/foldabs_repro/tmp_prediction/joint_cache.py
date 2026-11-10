"""Lossless, content-addressed cache for frozen four-chain online features."""
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile

import torch


def digest_file(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sequence_key(row):
    return hashlib.sha256(json.dumps(
        [row.tcra, row.tcrb, row.peptide, row.hla_sequence],
        separators=(',', ':')).encode()).hexdigest()


def cacheable(row):
    # Training mismatches remain online, even if IDs are stable across epochs.
    return int(row.label) == 1 or str(row.sample_id).startswith(('pepneg_val_', 'pepneg_test_'))


class JointFeatureCache:
    def __init__(self, root, spec, *, budget_gib=500, min_free_gib=100):
        self.spec = json.loads(json.dumps(spec, sort_keys=True))
        self.fingerprint = hashlib.sha256(json.dumps(self.spec, sort_keys=True).encode()).hexdigest()
        self.root = Path(root)
        self.directory = self.root / self.fingerprint
        self.directory.mkdir(parents=True, exist_ok=True)
        self.budget = int(budget_gib * 2**30)
        self.min_free = int(min_free_gib * 2**30)
        if self.budget <= 0 or self.min_free < 0:
            raise ValueError('Invalid cache capacity')
        with self.lock():
            path = self.directory / 'spec.json'
            if path.exists():
                if json.loads(path.read_text()) != self.spec:
                    raise ValueError('Joint cache specification mismatch')
            else:
                path.write_text(json.dumps(self.spec, indent=2, sort_keys=True) + '\n')

    @contextmanager
    def lock(self):
        with (self.root / '.write.lock').open('a') as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            yield

    def path(self, key):
        if len(key) != 64 or any(c not in '0123456789abcdef' for c in key):
            raise ValueError('Invalid sequence hash')
        return self.directory / f'{key}.pt.gz'

    def contains(self, key):
        return self.path(key).is_file()

    def load(self, key, device):
        with gzip.open(self.path(key), 'rb') as stream:
            record = torch.load(stream, map_location='cpu', weights_only=True)
        if record['fingerprint'] != self.fingerprint or record['key'] != key:
            raise ValueError('Joint cache identity mismatch')
        values = tuple(record['features'])
        if len(values) not in (4, 7):
            raise ValueError('Invalid joint feature tuple')
        # Geometry heads do not consume p_dist. None avoids storing it twice.
        if any(v is None for i, v in enumerate(values) if not (len(values) == 7 and i == 2)):
            raise ValueError('Incomplete joint features')
        return tuple(v.to(device) if v is not None else None for v in values)

    def save(self, key, features):
        """Return False if capacity is insufficient; never reduce tensor precision."""
        path = self.path(key)
        values = tuple(None if len(features) == 7 and i == 2 else v.detach().cpu().contiguous()
                       for i, v in enumerate(features))
        raw_bytes = sum(v.numel() * v.element_size() for v in values if v is not None)
        with self.lock():
            if path.exists():
                return True
            used = sum(p.stat().st_size for p in self.root.glob('*/*.pt.gz'))
            # Reserve uncompressed size before writing: compression is not guaranteed.
            if used + raw_bytes + 65536 > self.budget or shutil.disk_usage(self.root).free < self.min_free + raw_bytes + 65536:
                return False
            fd, temporary = tempfile.mkstemp(prefix='.pending-', dir=self.directory)
            os.close(fd)
            try:
                with gzip.open(temporary, 'wb', compresslevel=1) as stream:
                    torch.save({'fingerprint': self.fingerprint, 'key': key, 'features': values}, stream)
                actual = Path(temporary).stat().st_size
                if used + actual > self.budget or shutil.disk_usage(self.root).free < self.min_free:
                    return False
                os.replace(temporary, path)
            finally:
                Path(temporary).unlink(missing_ok=True)
        return True
