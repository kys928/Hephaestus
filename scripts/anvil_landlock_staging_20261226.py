"""No-mount-admin staging isolation candidate.

Linux >= Landlock ABI 3 plus libseccomp. This is a staging-only domain: no
GPU ioctls, no arbitrary execution, no model inference. A future inference
domain must not have Global in its allowed reads. No source-volume mutations.
"""
import ctypes as C
import ctypes.util
import errno,os,platform,resource,stat,threading
from pathlib import Path
LIBC=C.CDLL(None,use_errno=True)
EXECUTE=1<<0;WRITE=1<<1;READ=1<<2;READ_DIR=1<<3
REMOVE_DIR=1<<4;REMOVE_FILE=1<<5;MAKE_CHAR=1<<6;MAKE_DIR=1<<7
MAKE_REG=1<<8;MAKE_SOCK=1<<9;MAKE_FIFO=1<<10;MAKE_BLOCK=1<<11
MAKE_SYM=1<<12;REFER=1<<13;TRUNCATE=1<<14
HANDLED=(1<<15)-1
READONLY=READ|READ_DIR
SCRATCH=READ|READ_DIR|WRITE|REMOVE_DIR|REMOVE_FILE|MAKE_DIR|MAKE_REG|MAKE_SYM|REFER|TRUNCATE
# No execution of scratch-created files. Interpreter/runtime executables only.
RUNTIME_READ=EXECUTE|READ|READ_DIR
PR_SET_NO_NEW_PRIVS=38
SYS_CREATE,SYS_ADD,SYS_RESTRICT=444,445,446
SCMP_ACT_ALLOW=0x7fff0000
SCMP_ACT_ERRNO=0x00050000|errno.EPERM
class Ruleset(C.Structure):
    _fields_=[("handled_access_fs",C.c_uint64)]
class PathRule(C.Structure):
    _pack_=1
    _fields_=[("allowed_access",C.c_uint64),("parent_fd",C.c_int32)]

# Landlock alone does not mediate path metadata changes or every ioctl.
# Block the entire families globally in the staging domain. No later CUDA
# load is allowed in this domain; a separate inference domain is required.
DENY_SYSCALLS=(
    "chmod","fchmod","fchmodat","fchmodat2","chown","lchown","fchown","fchownat",
    "utime","utimes","futimesat","utimensat","setxattr","lsetxattr","fsetxattr",
    "removexattr","lremovexattr","fremovexattr","ioctl","fcntl","flock",
    "mount","umount2","move_mount","open_tree","fsopen","fsconfig","fsmount",
    "fspick","mount_setattr","pivot_root","unshare","setns","chroot",
    "ptrace","process_vm_writev","pidfd_getfd","open_by_handle_at","name_to_handle_at",
    "io_uring_setup","io_uring_enter","io_uring_register",
    "bpf","kexec_load","kexec_file_load","init_module","finit_module","delete_module",
)
# fchmodat2 x86_64 syscall number, if older libseccomp does not know the name.
X86_FALLBACK={"fchmodat2":452}

def _sys(number,*args):
    C.set_errno(0)
    result=LIBC.syscall(C.c_long(number),*args)
    if result<0:
        code=C.get_errno();raise OSError(code,os.strerror(code))
    return int(result)

def abi_version():
    if platform.machine()!="x86_64" or platform.system()!="Linux":
        raise PermissionError("only pinned Linux x86_64 ABI admitted")
    return _sys(SYS_CREATE,C.c_void_p(),C.c_size_t(0),C.c_uint(1))

def _canonical(p,*,directory=True):
    p=Path(p)
    if not p.is_absolute() or p.resolve(strict=True)!=p or p.is_symlink():
        raise PermissionError("canonical path required")
    if directory and not p.is_dir():raise PermissionError("directory required")
    return p

def _rule(fd,p,access):
    p=_canonical(p,directory=False)
    if not p.is_dir():access &= ~(READ_DIR|REMOVE_DIR|REMOVE_FILE|MAKE_CHAR|MAKE_DIR|MAKE_REG|MAKE_SOCK|MAKE_FIFO|MAKE_BLOCK|MAKE_SYM|REFER)
    parent=os.open(p,os.O_PATH|os.O_CLOEXEC|os.O_NOFOLLOW)
    try:_sys(SYS_ADD,C.c_int(fd),C.c_int(1),C.byref(PathRule(access,parent)),C.c_uint(0))
    finally:os.close(parent)

def _seccomp_library():
    name=ctypes.util.find_library("seccomp")
    if not name:raise PermissionError("libseccomp unavailable")
    lib=C.CDLL(name,use_errno=True)
    lib.seccomp_init.argtypes=[C.c_uint32];lib.seccomp_init.restype=C.c_void_p
    lib.seccomp_rule_add.argtypes=[C.c_void_p,C.c_uint32,C.c_int,C.c_uint];lib.seccomp_rule_add.restype=C.c_int
    lib.seccomp_syscall_resolve_name.argtypes=[C.c_char_p];lib.seccomp_syscall_resolve_name.restype=C.c_int
    lib.seccomp_load.argtypes=[C.c_void_p];lib.seccomp_load.restype=C.c_int
    lib.seccomp_release.argtypes=[C.c_void_p]
    return lib
def _metadata_filter(lib,*,inference=False):
    ctx=lib.seccomp_init(SCMP_ACT_ALLOW)
    if not ctx:raise PermissionError("seccomp init failed")
    try:
        for name in DENY_SYSCALLS:
            if inference and name in ('ioctl','fcntl','flock'):continue
            nr=lib.seccomp_syscall_resolve_name(name.encode())
            if nr<0:nr=X86_FALLBACK.get(name,-1)
            if nr<0:raise PermissionError("unknown mandatory blocked syscall: "+name)
            code=lib.seccomp_rule_add(ctx,SCMP_ACT_ERRNO,nr,0)
            if code!=0:raise OSError(-code,"seccomp mandatory rule failed")
        if lib.seccomp_load(ctx)!=0:raise PermissionError("seccomp load failed")
    finally:lib.seccomp_release(ctx)

def restrict_staging(scratch,source,*,runtime_ro=(),runtime_exec=(),require_mount=True):
    scratch=_canonical(scratch);source=_canonical(source)
    if scratch==source or scratch in source.parents or source in scratch.parents:
        raise PermissionError("source and scratch overlap")
    if any(scratch.iterdir()):raise PermissionError('fresh empty scratch required; preexisting aliases prohibited')
    if scratch.stat().st_mode&0o077:
        raise PermissionError("scratch must be private")
    if require_mount and (not os.path.ismount(source) or scratch.stat().st_dev==source.stat().st_dev):
        raise PermissionError("source mount must be separate from scratch device")
    read_dirs=[_canonical(p) for p in runtime_ro]
    exec_dirs=[_canonical(p) for p in runtime_exec]
    for p in read_dirs+exec_dirs:
        if p==scratch or p in scratch.parents or scratch in p.parents or p==source or p in source.parents or source in p.parents:
            raise PermissionError("allowlist overlaps source or scratch")
    version=abi_version()
    if version<3:raise PermissionError("Landlock ABI >=3 required for truncate and refer enforcement")
    lib=_seccomp_library()
    # Do not inherit a writable source fd. This helper must run single-threaded,
    # fresh child, before external runtime imports or opening model files.
    hard=resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if hard==resource.RLIM_INFINITY or hard>10**7:raise PermissionError("unsafe fd ceiling")
    os.closerange(3,int(hard))
    if LIBC.prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)!=0:
        raise PermissionError("could not set no_new_privs")
    attr=Ruleset(HANDLED)
    fd=_sys(SYS_CREATE,C.byref(attr),C.c_size_t(C.sizeof(attr)),C.c_uint(0))
    try:
        _rule(fd,scratch,SCRATCH)
        _rule(fd,source,READONLY)
        for p in read_dirs:_rule(fd,p,READONLY)
        for p in exec_dirs:_rule(fd,p,RUNTIME_READ)
        # Standard device endpoints only; no GPU device access in staging.
        for name,access in (("null",READ|WRITE),("zero",READ),("random",READ),("urandom",READ)):
            p=Path("/dev")/name
            if p.exists() and stat.S_ISCHR(p.stat().st_mode):_rule(fd,p,access)
        _sys(SYS_RESTRICT,C.c_int(fd),C.c_uint(0))
    finally:os.close(fd)
    _metadata_filter(lib)
    return {"landlock_abi":version,"handled_fs_mask":HANDLED,"metadata_blocked":True,
            "source_read_only_domain":True,"scratch_write_domain":True,"gpu_ioctls_allowed":False}

def validate_gpu_paths(paths,*,require_gpu=True):
    """Allow one actual physical index, not specifically nvidia0. A CUDA
    logical count/device check remains mandatory after kernel guard install."""
    import re
    names=[str(p) for p in paths]
    if len(set(names))!=len(names):raise PermissionError("duplicate GPU device")
    allowed=r"/dev/(?:nvidia[0-9]+|nvidiactl|nvidia-uvm|nvidia-uvm-tools|nvidia-modeset|nvidia-caps/nvidia-cap[0-9]+)"
    if any(not re.fullmatch(allowed,n) for n in names):raise PermissionError("unexpected GPU device path")
    numeric=[n for n in names if re.fullmatch(r"/dev/nvidia[0-9]+",n)]
    if require_gpu and (len(numeric)!=1 or "/dev/nvidiactl" not in names):
        raise PermissionError("exact one physical GPU device and control node required")
    return {"physical_gpu_nodes":numeric,"gpu_device_count":len(names)}

def verify_self_task_comm():
    # Match the traced CUDA syscall, including O_CREAT and O_TRUNC on an
    # already-existing future thread comm inode; no new directory entry.
    results=[]
    def child():
        try:
            path=Path("/proc")/str(os.getpid())/"task"/str(threading.get_native_id())/"comm"
            fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_TRUNC|os.O_CLOEXEC,0o666)
            try:
                if os.write(fd,b"anvil-cuda-comm")!=15:raise RuntimeError("thread comm write differs")
            finally:os.close(fd)
            if path.read_bytes().strip()!=b"anvil-cuda-comm":raise RuntimeError("thread comm readback differs")
            results.append(True)
        except Exception as e:results.append(e)
    t=threading.Thread(target=child,daemon=True);t.start();t.join(timeout=3)
    if t.is_alive() or len(results)!=1:raise TimeoutError("self proc task thread probe")
    if results[0] is not True:raise results[0]
    return True

def restrict_inference(scratch,forbidden_global,*,runtime_ro=(),runtime_exec=(),require_mount=True,require_gpu=True):
    """Separate, fresh inference child. Global is not granted any read,
    execute or write rule; it has no inherited FD from the staging process.
    Device ioctls can operate only on explicitly admitted runtime/device files.
    The metadata-syscall filter remains mandatory globally.
    """
    scratch=_canonical(scratch);source=_canonical(forbidden_global)
    if scratch==source or scratch in source.parents or source in scratch.parents:
        raise PermissionError("source and scratch overlap")
    if scratch.stat().st_mode&0o077:raise PermissionError("private scratch required")
    if require_mount and (not os.path.ismount(source) or scratch.stat().st_dev==source.stat().st_dev):
        raise PermissionError("source mount must be separate from scratch device")
    for p in scratch.rglob("*"):
        if p.is_symlink() or p.is_file() and p.stat().st_nlink!=1:raise PermissionError("staged local alias denied")
        if p.stat().st_dev!=scratch.stat().st_dev:raise PermissionError("nested mount in local scratch")
    read_dirs=[_canonical(p) for p in runtime_ro];exec_dirs=[_canonical(p) for p in runtime_exec]
    # CUDA names newly created threads via /proc/self/task/<tid>/comm.
    # Resolve in this exact inference process, not its parent. Allow only
    # WRITE and TRUNCATE under its own numeric task subtree, never /proc root,
    # other processes, file creation, metadata changes, or Global.
    task_root=_canonical(Path("/proc")/str(os.getpid())/"task")
    if task_root!=Path("/proc/self/task").resolve(strict=True) or not Path("/proc").is_mount():
        raise PermissionError("self proc task identity differs")
    for p in read_dirs+exec_dirs:
        if p==scratch or p in scratch.parents or scratch in p.parents or p==source or p in source.parents or source in p.parents:
            raise PermissionError("allowlist overlaps source or scratch")
    gpu=[]
    for p in sorted(Path("/dev").glob("nvidia*")):
        if p.is_symlink():raise PermissionError("linked GPU device denied")
        if stat.S_ISCHR(p.stat().st_mode):gpu.append(p)
        elif p.name=="nvidia-caps" and p.is_dir():
            for child in sorted(p.glob("nvidia-cap*")):
                if child.is_symlink() or not stat.S_ISCHR(child.stat().st_mode):raise PermissionError("unexpected GPU cap device")
                gpu.append(child)
    device_receipt=validate_gpu_paths(gpu,require_gpu=require_gpu)
    version=abi_version()
    if version<3:raise PermissionError("Landlock ABI >=3 required")
    lib=_seccomp_library()
    hard=resource.getrlimit(resource.RLIMIT_NOFILE)[0]
    if hard==resource.RLIM_INFINITY or hard>10**7:raise PermissionError("unsafe fd ceiling")
    os.closerange(3,int(hard))
    if LIBC.prctl(PR_SET_NO_NEW_PRIVS,1,0,0,0)!=0:raise PermissionError("no_new_privs unavailable")
    attr=Ruleset(HANDLED);fd=_sys(SYS_CREATE,C.byref(attr),C.c_size_t(C.sizeof(attr)),C.c_uint(0))
    try:
        _rule(fd,scratch,SCRATCH)
        for p in read_dirs:_rule(fd,p,READONLY)
        for p in exec_dirs:_rule(fd,p,RUNTIME_READ)
        _rule(fd,task_root,READONLY|WRITE|TRUNCATE)
        # Listing devices is allowed, but regular-file reads/writes require an
        # exact rule; no broad /dev write rule or /dev/shm write grant.
        _rule(fd,Path("/dev"),READ_DIR)
        for p in gpu:_rule(fd,p,READ|WRITE)
        for name,access in (("null",READ|WRITE),("zero",READ),("random",READ),("urandom",READ)):
            p=Path("/dev")/name
            if p.exists() and stat.S_ISCHR(p.stat().st_mode):_rule(fd,p,access)
        _sys(SYS_RESTRICT,C.c_int(fd),C.c_uint(0))
    finally:os.close(fd)
    _metadata_filter(lib,inference=True)
    if verify_self_task_comm() is not True:raise PermissionError("self task thread naming not verified")
    return {"landlock_abi":version,"handled_fs_mask":HANDLED,"metadata_blocked":True,
            "global_open_read_write_denied":True,"scratch_write_domain":True,"gpu_device_count":len(gpu),"physical_gpu_nodes":device_receipt["physical_gpu_nodes"],
            "proc_task_write_scope":"self_numeric_task_only","proc_task_write_mask":WRITE|TRUNCATE,"proc_thread_comm_verified":True}
