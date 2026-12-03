import os
import signal
import subprocess
import time
import logging

logger = logging.getLogger(__name__)


def start_process(cmd, verbose=False, startup_timeout=5):

    logging.debug(f"Starting process {cmd}")


    proc = subprocess.Popen(
        cmd,
        stdout=None if verbose else subprocess.DEVNULL,
        stderr=None if verbose else subprocess.DEVNULL,
        preexec_fn=os.setsid if os.name != "nt" else None,
    )
    # Wait a moment and see if it died immediately
    try:
        proc.wait(timeout=startup_timeout)
    except subprocess.TimeoutExpired:
        return proc          # still running – success
    else:
        # Process ended before timeout – treat as launch failure
        raise RuntimeError(f"Process {proc.pid} exited immediately with code {proc.returncode}")


def _signal_process(proc, sig):
    """Send *sig* to the process group of *proc* (or to *proc* on Windows).

    ``signal.SIGKILL`` does not exist on Windows, so the Windows branch is
    keyed off the graceful signal and treats everything else as a hard kill.
    """
    if os.name == "nt":
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()
        return

    os.killpg(os.getpgid(proc.pid), sig)


def stop_process(proc, timeout=30):
    """
    Stop a process gracefully, then forcefully if necessary.

    The process status is polled every second instead of using a fixed
    blocking wait.  If the process does not terminate within *timeout*
    seconds, a TimeoutError is raised so that the orchestrator can react
    accordingly and avoid starting a conflicting process.

    A process that already died (e.g. the model server crashed mid-request)
    has no process group left to signal. That case is a successful cleanup:
    ``ProcessLookupError`` must not turn a crash into an error in the caller's
    cleanup path.
    """
    
    logging.debug(f"Stopping process {proc}")
    
    
    if proc is None:
        return

    # 1. Send graceful termination signal
    try:
        _signal_process(proc, signal.SIGTERM)
    except ProcessLookupError:
        logging.debug(f"Process {proc.pid} is already gone")
        return

    # 2. Poll every second until the process exits or timeout expires
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if proc.poll() is not None:          # process has exited
            return
        time.sleep(1)

    # 3. Graceful shutdown failed – force kill the process
    try:
        _signal_process(proc, signal.SIGKILL)
    except ProcessLookupError:
        logging.debug(f"Process {proc.pid} is already gone")
        return

    # 4. Wait a little longer, checking periodically
    kill_grace = 10  # seconds
    start = time.monotonic()
    while time.monotonic() - start < kill_grace:
        if proc.poll() is not None:
            return
        time.sleep(1)

    # 5. Still alive – raise an error so the caller knows the stop failed
    raise TimeoutError(
        f"Process {proc.pid} could not be stopped within "
        f"{timeout + kill_grace} seconds."
    )
