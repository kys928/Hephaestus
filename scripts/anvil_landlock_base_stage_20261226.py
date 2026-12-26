"""Narrow adapter for the pinned base-cache copy inside metadata-denied staging.
No source mutation: create local destination 0400 atomically, rather than
chmod after write. All pinned staging/hash/index/deadline logic remains.
"""
from pathlib import Path
from hashlib import sha1
from types import ModuleType
PIN="4071f477c60caf2f3e5854a890a89a8e538d6f1f"
BEFORE=b'with open_regular(src,remaining) as inp,dst.open("xb") as out:'
AFTER=b'with open_regular(src,remaining) as inp,os.fdopen(os.open(dst,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),"wb") as out:'
CHMOD=b'        dst.chmod(0o400)\n'
def adapt(raw):
    if sha1(b"blob "+str(len(raw)).encode()+b"\0"+raw).hexdigest()!=PIN:
        raise PermissionError("pinned staging helper differs")
    if raw.count(BEFORE)!=1 or raw.count(CHMOD)!=1:
        raise PermissionError("scratch-only staging replacement differs")
    modified=raw.replace(BEFORE,AFTER,1).replace(CHMOD,b'        if dst.stat().st_mode & 0o777 != 0o400:raise PermissionError("local staging mode differs")\n',1)
    return modified

def guarded_stager(path):
    path=Path(path).resolve(strict=True)
    module=ModuleType("anvil_landlock_base_stage")
    module.__file__=str(path)
    exec(compile(adapt(path.read_bytes()),str(path),"exec"),module.__dict__)
    return module.stage_cached_population
