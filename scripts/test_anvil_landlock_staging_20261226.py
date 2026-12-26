"""Actual kernel-level staging guard regression; no model or provider calls."""
import errno,fcntl,json,os,subprocess,sys,tempfile
from pathlib import Path
from anvil_landlock_staging_20261226 import restrict_staging,restrict_inference,abi_version

def denied(label,fn,checks):
    try:fn()
    except OSError as e:
        if e.errno not in (errno.EPERM,errno.EACCES,errno.EXDEV):raise
        checks[label]=e.errno
    else:raise AssertionError(label+" unexpectedly permitted")
def child(root):
    root=Path(root);scratch=root/"scratch";source=root/"source";outside=root/"outside"
    p=source/"fixture";q=scratch/"fresh"
    # Runtime already imported and no external files held open.
    permit=restrict_staging(scratch,source,require_mount=False)
    assert p.read_text()=="untouched"
    assert list(source.iterdir())==[p]
    q.write_text("local write allowed");assert q.read_text()=="local write allowed"
    sealed=scratch/'sealed'
    with os.fdopen(os.open(sealed,os.O_WRONLY|os.O_CREAT|os.O_EXCL|os.O_NOFOLLOW,0o400),'wb') as stream:stream.write(b'atomic read-only create')
    assert sealed.stat().st_mode&0o777==0o400 and sealed.read_bytes()==b'atomic read-only create'
    os.symlink(p,scratch/"escape")
    assert (scratch/"escape").read_text()=="untouched"
    checks={}
    denied("source_write",lambda:p.write_text("bad"),checks)
    denied("source_append",lambda:p.open("a"),checks)
    denied("source_truncate",lambda:os.truncate(p,0),checks)
    denied("source_create",lambda:(source/"new").touch(),checks)
    denied("source_unlink",lambda:p.unlink(),checks)
    denied("source_rename",lambda:p.rename(source/"moved"),checks)
    denied("symlink_escape_write",lambda:(scratch/"escape").write_text("bad"),checks)
    denied("dotdot_escape_write",lambda:(scratch/"../source/fixture").write_text("bad"),checks)
    denied("hardlink_escape",lambda:os.link(p,scratch/"link"),checks)
    denied("rename_scratch_to_source",lambda:q.rename(source/"from_scratch"),checks)
    denied("outside_read",lambda:(outside/"secret").read_text(),checks)
    denied("outside_write",lambda:(outside/"secret").write_text("bad"),checks)
    denied("source_chmod",lambda:os.chmod(p,0o777),checks)
    denied("source_chown",lambda:os.chown(p,os.getuid(),os.getgid()),checks)
    denied("source_utime",lambda:os.utime(p,None),checks)
    denied("source_setxattr",lambda:os.setxattr(p,b"user.guard",b"bad"),checks)
    with p.open("rb") as f:denied("source_ioctl",lambda:fcntl.ioctl(f,0x80086601,0),checks)
    denied("scratch_chmod_blocked_by_metadata_filter",lambda:os.chmod(q,0o400),checks)
    # A descendant cannot relax the domain to access denied files.
    pid=os.fork()
    if pid==0:
        try:(outside/"secret").read_text()
        except OSError:os._exit(0)
        else:os._exit(1)
    assert os.waitpid(pid,0)[1]==0
    print(json.dumps({"guard":permit,"denial_checks":checks,"descendant_inherits":True}),flush=True)
def inference_child(root):
    root=Path(root);scratch=root/'inference-scratch';source=root/'source';p=source/'fixture'
    result=restrict_inference(scratch,source,require_mount=False,require_gpu=False)
    checks={}
    assert (scratch/'local').read_text()=='staged'
    denied('inference_global_read',lambda:p.read_text(),checks)
    denied('inference_global_write',lambda:p.write_text('bad'),checks)
    denied('inference_global_metadata',lambda:os.chmod(p,0o777),checks)
    os.symlink(p,scratch/'escape')
    denied('inference_symlink_read',lambda:(scratch/'escape').read_text(),checks)
    print(json.dumps({'inference_guard':result,'denial_checks':checks}),flush=True)

def parent():
    print("LANDLOCK_ABI="+str(abi_version()),flush=True)
    from anvil_landlock_base_stage_20261226 import adapt
    raw=(Path(__file__).parent/'anvil_ctde_sequential_stage.py').read_bytes()
    modified=adapt(raw);compile(modified,'guarded_staging','exec')
    assert b'dst.chmod(0o400)' not in modified and b'os.O_NOFOLLOW,0o400' in modified
    try:adapt(raw+b' ')
    except PermissionError:pass
    else:raise AssertionError('changed pinned source admitted')
    with tempfile.TemporaryDirectory() as root:
        base=Path(root);source=base/"source";scratch=base/"scratch";outside=base/"outside"
        for p in (source,scratch,outside):p.mkdir(mode=0o700)
        p=source/"fixture";p.write_text("untouched");(outside/"secret").write_text("outside")
        before=(p.stat().st_mode,p.stat().st_uid,p.stat().st_gid,p.stat().st_mtime_ns,p.stat().st_size)
        subprocess.run([sys.executable,__file__,"--child",str(base)],check=True)
        after=(p.stat().st_mode,p.stat().st_uid,p.stat().st_gid,p.stat().st_mtime_ns,p.stat().st_size)
        assert before==after and p.read_text()=="untouched" and list(source.iterdir())==[p]
        assert (outside/"secret").read_text()=="outside"
        inf=base/'inference-scratch';inf.mkdir(mode=0o700);(inf/'local').write_text('staged')
        subprocess.run([sys.executable,__file__,'--inference-child',str(base)],check=True)
        # Separate child: fail closed on overlapping paths, nonempty scratch,
        # missing mount; these failures occur before source access.
        for mode in ("overlap","not_empty","mount_required"):
            scratch2=base/("scratch-"+mode);scratch2.mkdir(mode=0o700)
            if mode=="not_empty":(scratch2/"alias").symlink_to(p)
            proc=subprocess.run([sys.executable,__file__,"--negative",mode,str(scratch2),str(source)],check=False,capture_output=True)
            assert proc.returncode==0,(mode,proc.stderr.decode())
    print("PASS: actual Landlock+seccomp, immutable source, denied metadata and symlink escape, fail-closed configurations")
if __name__=="__main__":
    if len(sys.argv)>1 and sys.argv[1]=="--child":child(sys.argv[2])
    elif len(sys.argv)>1 and sys.argv[1]=="--inference-child":inference_child(sys.argv[2])
    elif len(sys.argv)>1 and sys.argv[1]=="--negative":
        mode,scratch,source=sys.argv[2:]
        try:restrict_staging(source if mode=="overlap" else scratch,source,require_mount=mode=="mount_required")
        except (OSError,PermissionError):sys.exit(0)
        sys.exit(1)
    else:parent()
