"""Cross-process exclusive lock for operations that mutate coordinated storage."""
from __future__ import annotations
from contextlib import contextmanager
from functools import wraps
from pathlib import Path
import threading

_thread_lock=threading.RLock()

@contextmanager
def storage_file_lock(lock_path:Path|None=None):
    from src.config import settings
    path=Path(lock_path or (settings.project_root/"data"/".documind-storage.lock"))
    path.parent.mkdir(parents=True,exist_ok=True)
    with _thread_lock:
        handle=path.open("a+b")
        try:
            handle.seek(0)
            if not handle.read(1):
                handle.seek(0);handle.write(b"\0");handle.flush()
            handle.seek(0)
            if __import__("os").name=="nt":
                import msvcrt
                msvcrt.locking(handle.fileno(),msvcrt.LK_LOCK,1)
            else:
                import fcntl
                fcntl.flock(handle.fileno(),fcntl.LOCK_EX)
            try:yield
            finally:
                handle.seek(0)
                if __import__("os").name=="nt":
                    import msvcrt
                    msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)
                else:
                    import fcntl
                    fcntl.flock(handle.fileno(),fcntl.LOCK_UN)
        finally:handle.close()

def serialized_storage_operation(function):
    """Serialize a complete storage mutation across app processes and threads."""
    @wraps(function)
    def wrapped(*args,**kwargs):
        with storage_file_lock():
            return function(*args,**kwargs)
    return wrapped
