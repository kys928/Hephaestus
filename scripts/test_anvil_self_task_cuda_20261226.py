"""Reference Linux CPU proof for narrowly scoped own-thread proc rule.
Synthetic mount data only; no provider, GPU, model or Global access."""
import errno,os,sys,tempfile,subprocess,threading
from pathlib import Path
from anvil_landlock_staging_20261226 import restrict_inference,WRITE,TRUNCATE
from anvil_posthoc_split_worker_20261226 import runtime_paths
def deny(fn):
    try:
        value=fn()
    except OSError as e:
        if e.errno not in (errno.EACCES,errno.EPERM,errno.EROFS,errno.EBADF,errno.ENOENT):raise
        return e.errno
    else:
        if type(value) is int:os.close(value)
        raise AssertionError("forbidden access admitted")
def child(work,source,parent):
    work=Path(work);source=Path(source)
    # Adversarial inherited fd must be closed before admitting the guard.
    inherited=os.open(source,os.O_RDWR);ro,exe=runtime_paths()
    guard=restrict_inference(work,Path("/dev/shm"),runtime_ro=ro,runtime_exec=exe,require_gpu=False)
    assert guard["proc_task_write_scope"]=="self_numeric_task_only"
    assert guard["proc_task_write_mask"]==WRITE|TRUNCATE and guard["proc_thread_comm_verified"] is True
    assert guard["global_open_read_write_denied"] and guard["metadata_blocked"]
    assert deny(lambda:os.read(inherited,1))==errno.EBADF
    deny(lambda:os.open(source,os.O_RDONLY))
    deny(lambda:os.open(source,os.O_WRONLY))
    deny(lambda:os.open(source.parent/"new",os.O_WRONLY|os.O_CREAT|os.O_EXCL,0o600))
    # Linux proc magic link aliases must resolve to the protected underlying inode.
    rootlink=Path("/proc/self/task")/str(threading.get_native_id())/"root"
    alias=rootlink/str(source).lstrip("/")
    deny(lambda:os.open(alias,os.O_RDONLY))
    deny(lambda:os.open(alias,os.O_WRONLY))
    fd_alias=Path("/proc/self/fd")/str(inherited)
    deny(lambda:os.open(fd_alias,os.O_RDONLY))
    # Current PID TASK subtree only. Do not write to these paths even if an
    # unexpectedly broad rule admits open: test fails immediately.
    deny(lambda:os.open(Path("/proc")/str(parent)/"task"/str(parent)/"comm",os.O_WRONLY))
    deny(lambda:os.open(Path("/proc")/str(os.getpid())/"comm",os.O_WRONLY))
    deny(lambda:os.open("/proc/sys/kernel/hostname",os.O_WRONLY))
    deny(lambda:os.open("/dev/full",os.O_RDWR))
    fd=os.open("/dev/null",os.O_RDWR);os.close(fd)
    local=work/"local";local.write_text("local scratch")
    deny(lambda:os.chmod(local,0o777))
    symlink=work/"symlink";symlink.symlink_to(source)
    deny(lambda:os.open(symlink,os.O_RDONLY))
    deny(lambda:os.open(symlink,os.O_WRONLY))
    # Verify a second independently created future thread with the exact
    # O_CREAT|O_TRUNC flags and no metadata relaxation.
    marks=[]
    def future():
        try:
            path=Path("/proc/self/task")/str(threading.get_native_id())/"comm"
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_TRUNC,0o666)
            try:os.write(fd,b"anvil-future")
            finally:os.close(fd)
            marks.append(path.read_bytes().strip()==b"anvil-future")
        except Exception as e:marks.append(e)
    t=threading.Thread(target=future);t.start();t.join(3)
    assert marks==[True],marks
    print("PASS: future-thread comm write/readback; Global/magic-links/FD/other-PID/proc-sys denied, metadata/device/private scratch enforced")
def parent():
    d=Path("/dev/shm")/("anvil-self-task-"+str(os.getpid()));d.mkdir(mode=0o700)
    try:
        source=d/"fixture";source.write_text("protected")
        with tempfile.TemporaryDirectory() as work:
            subprocess.run([sys.executable,__file__,"--child",work,str(source),str(os.getpid())],check=True)
        assert source.read_text()=="protected" and not (d/"new").exists()
    finally:source.unlink();d.rmdir()
    print("PASS: immutable protected mount after two future-thread comm proofs")
if __name__=="__main__":
    if len(sys.argv)>1:child(*sys.argv[2:])
    else:parent()
