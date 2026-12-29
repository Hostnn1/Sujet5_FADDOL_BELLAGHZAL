"""Extraction sans écrasement et contrôle de chaque octet."""
from pathlib import Path
import hashlib, zipfile

root = Path(__file__).resolve().parents[1]
archive = root / 'archive.zip'
raw = root / 'data/raw'
digest = 'fff0f15b1f848f0d834f8df58ca2e3273bda21e37bd9a895acf66de60521ba10'
def verify():
    if hashlib.sha256(archive.read_bytes()).hexdigest() != digest:
        raise ValueError("Archive différente de la copie initiale")

verify()
with zipfile.ZipFile(archive) as z:
    names = z.namelist()
    assert len(names) == len(set(names))
    for name in names:
        path = raw / name
        assert path.resolve().is_relative_to(raw.resolve())
        content = z.read(name)  # vérifie également le CRC
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open('xb') as out:
                out.write(content)
        if path.read_bytes() != content:
            raise ValueError(name)
    assert {p.relative_to(raw).as_posix() for p in raw.rglob('*') if p.is_file()} == set(names)
    print(len(names), 'fichiers vérifiés')
verify()
