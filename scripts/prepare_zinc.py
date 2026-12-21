"""Build and verify the full LinkerNet ZINC index."""
import os
import pickle
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dad import ROOT, LINKERNET as LINKER
OUT = ROOT / 'data/processed/index_full.pkl'
RAW = ROOT / 'data/zinc_difflinker'


def verify(path):
    import torch
    with path.open('rb') as stream:
        splits = pickle.load(stream)
    assert set(splits) == {'train', 'val', 'test'}
    for key, maximum in [('train',438610), ('val',400), ('test',400)]:
        rows = splits[key]
        print(key, len(rows), 'excluded', maximum-len(rows), flush=True)
        assert 0 < len(rows) <= maximum
        for i in (0, len(rows)//2, len(rows)-1):
            row = rows[i]
            mask = row['fragment_mask'].flatten()
            assert set(mask.tolist()) == {0,1,2}
            assert torch.equal(mask == 0, row['linker_mask'].flatten().bool())
            assert mask.numel() == row['mol'].GetNumAtoms()
            assert (mask == 0).sum() == row['link_mol'].GetNumAtoms()
            assert (mask != 0).sum() == row['frag_mol'].GetNumAtoms()


if __name__ == '__main__':
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        verify(OUT)
    else:
        tmp = OUT.with_suffix('.pkl.partial')
        env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str,[LINKER, ROOT/'.deps'])),
                   OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
        subprocess.run([sys.executable,'-B','-u',str(LINKER/'scripts/prepare_data.py'),
                        '--dataset','zinc_difflinker','--mode','full',
                        '--raw_path',str(RAW),'--dest',str(tmp)], env=env,check=True)
        verify(tmp)
        tmp.replace(OUT)
    print('Verified', OUT, OUT.stat().st_size)
