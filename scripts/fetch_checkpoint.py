#!/usr/bin/env python3
"""Download and verify the public inverter checkpoint (approximately 717 MiB)."""
import hashlib, os, pathlib, requests
base=os.environ.get('SCARF_HF_BASE','https://huggingface.co')
url=base+'/datasets/anpaurehf/openwebexpertselections/resolve/c1cdc53e1e49e886d0a37183f3a48329f954d0ba/inverter_v5_l10_multihot.pt'
out=pathlib.Path(os.environ.get('SCARF_CKPT_OUT',str(pathlib.Path(__file__).resolve().parents[1]/'data'/'inverter_v5_l10_multihot.pt')))
out.parent.mkdir(parents=True,exist_ok=True)
expected='cdd543a72c69c4fb09af82551627dca7ef79a1d750e257e972b731c27cc5c9ef'
h=hashlib.sha256()
with requests.get(url,stream=True,timeout=120) as r:
    r.raise_for_status()
    with open(out,'wb') as f:
        for chunk in r.iter_content(1024*1024):
            if chunk:f.write(chunk);h.update(chunk)
actual=h.hexdigest()
if actual!=expected:
    out.unlink(missing_ok=True)
    raise RuntimeError(f'Checkpoint hash mismatch: {actual}')
print(out,actual)
