"""ossfs on DLC intermittently fails open() with EFAULT ("Bad address"). Retry those opens."""
import builtins, errno, io, time

_open = io.open


def _retrying_open(*args, **kwargs):
    for i in range(12):
        try:
            return _open(*args, **kwargs)
        except OSError as e:
            if e.errno != errno.EFAULT or i == 11:
                raise
            print("OPEN_RETRY", i, args[0] if args else kwargs.get("file"), flush=True)
            time.sleep(min(30, 2 * (i + 1)))


builtins.open = _retrying_open
io.open = _retrying_open
