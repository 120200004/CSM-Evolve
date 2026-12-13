import hashlib
import json
import os
from pathlib import Path
import time
from contextlib import contextmanager

def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def write_json(path, value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".part")
    with tmp.open("w",encoding="utf-8") as h:
        json.dump(value,h,ensure_ascii=False,indent=2,allow_nan=False);h.flush();os.fsync(h.fileno())
    for attempt in range(8):
        try:
            os.replace(tmp,path)
            break
        except PermissionError:
            if attempt==7:raise
            time.sleep(0.1*(attempt+1))

def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def process_running(pid):
    if type(pid) is not int or pid<=0:return False
    if os.name=="nt":
        import ctypes
        from ctypes import wintypes
        kernel=ctypes.WinDLL("kernel32",use_last_error=True)
        kernel.OpenProcess.argtypes=[wintypes.DWORD,wintypes.BOOL,wintypes.DWORD]
        kernel.OpenProcess.restype=wintypes.HANDLE
        kernel.GetExitCodeProcess.argtypes=[wintypes.HANDLE,ctypes.POINTER(wintypes.DWORD)]
        kernel.CloseHandle.argtypes=[wintypes.HANDLE]
        handle=kernel.OpenProcess(0x1000,False,pid)
        if not handle:return None if ctypes.get_last_error()==5 else False
        try:
            code=wintypes.DWORD()
            return code.value==259 if kernel.GetExitCodeProcess(handle,ctypes.byref(code)) else None
        finally:kernel.CloseHandle(handle)
    try:os.kill(pid,0)
    except ProcessLookupError:return False
    except PermissionError:return None
    return True


def recycle(path, root):
    """Recycle an exact project artifact; never fall back to permanent deletion."""
    import subprocess
    path=Path(path)
    resolved=path.resolve();root=Path(root).resolve()
    if path.is_symlink() or resolved==root or not resolved.is_relative_to(root):
        raise ValueError("Refusing to recycle outside the intended directory")
    if not path.exists():return
    script="""$ErrorActionPreference='Stop'
Add-Type -AssemblyName Microsoft.VisualBasic
$target=$env:BBOB_RECYCLE_TARGET
if (Test-Path -LiteralPath $target -PathType Container) {
    [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteDirectory($target,[Microsoft.VisualBasic.FileIO.UIOption]::OnlyErrorDialogs,[Microsoft.VisualBasic.FileIO.RecycleOption]::SendToRecycleBin)
} else {
    [Microsoft.VisualBasic.FileIO.FileSystem]::DeleteFile($target,[Microsoft.VisualBasic.FileIO.UIOption]::OnlyErrorDialogs,[Microsoft.VisualBasic.FileIO.RecycleOption]::SendToRecycleBin)
}
"""
    subprocess.run(["powershell.exe","-NoProfile","-NonInteractive","-Command",script],
                   env=dict(os.environ,BBOB_RECYCLE_TARGET=str(resolved)),check=True,
                   capture_output=True,creationflags=subprocess.CREATE_NO_WINDOW)
    if path.exists():raise RuntimeError("Artifact was not moved to the recycle bin")


@contextmanager
def process_lock(path, *, wait=False):
    import msvcrt
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    with path.open("a+b") as lock:
        if path.stat().st_size==0:lock.write(b"0");lock.flush()
        while True:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
                break
            except OSError:
                if not wait:raise RuntimeError("Already running: "+path.name) from None
                time.sleep(.2)
        try:yield
        finally:
            lock.seek(0);msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)
