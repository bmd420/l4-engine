"""Hang-proof detached Colab runner + optional repo bundler for l4-engine.

Solves the Colab CLI WebSocket hang (`colab_cli/runtime.py` printing
`RuntimeError: Connection was lost.` without exiting) by:
  1. Submitting the optional repo tarball + script and launching it detached
     (reparented to PID 1) in a ~3s `colab exec` call.
  2. Polling incremental base64-encoded log bytes + atomic exit code via short
     ~2s `colab exec` calls (`PYTHONUNBUFFERED=1`, immediate process-tree kill
     on any `colab_cli` transport error or timeout, seamless retry at the exact
     byte offset with zero lost GPU work).

Usage:
  python probes/colab_pack.py <session> <runner_py> [path1 path2 ...]
  python probes/colab_pack.py --poll-interval 3 --idle-timeout 600 <session> <runner_py> [paths...]
"""
import argparse
import base64
import io
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import tempfile
import threading
import time


TRANSPORT_FATAL_MARKERS = (
    "RuntimeError:",
    "Connection was lost",
    "ConnectionResetError",
    "ConnectionRefusedError",
    "ConnectionAbortedError",
    "WebSocket",
    "TimeoutError",
    "Cannot connect",
    "Session not found",
    "Traceback (most recent call last):",
)


def _kill_proc_tree(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    try:
        if os.name == "nt":
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=10,
            )
        else:
            proc.kill()
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _run_short_colab_exec(
    session: str,
    script_text: str,
    marker_prefix: str,
    exec_timeout: int = 45,
    retries: int = 4,
) -> tuple[bool, str, str]:
    """Run a short-lived `colab exec` with unbuffered stdout, transport-error detection, and tree-kill."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    last_err = ""
    for attempt in range(1, retries + 1):
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
            tf.write(script_text)
            tmp_path = tf.name

        try:
            cmd = ["colab", "exec", "-s", session, "--timeout", str(exec_timeout), "-f", tmp_path]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )

            marker_line: list[str] = []
            all_lines: list[str] = []
            fatal_err: list[str] = []

            def _reader() -> None:
                assert proc.stdout is not None
                try:
                    for raw in proc.stdout:
                        line = raw.rstrip("\r\n")
                        all_lines.append(line)
                        if line.startswith(marker_prefix):
                            marker_line.append(line)
                            continue
                        if any(m in line for m in TRANSPORT_FATAL_MARKERS):
                            fatal_err.append(line)
                            time.sleep(0.15)
                            _kill_proc_tree(proc)
                            return
                except Exception:
                    pass

            t = threading.Thread(target=_reader, daemon=True)
            t.start()

            deadline = time.monotonic() + exec_timeout + 12.0
            timed_out = False
            while proc.poll() is None:
                if time.monotonic() > deadline:
                    timed_out = True
                    _kill_proc_tree(proc)
                    break
                time.sleep(0.15)

            t.join(timeout=3.0)
            if proc.stdout is not None:
                try:
                    proc.stdout.close()
                except Exception:
                    pass

            if marker_line and not fatal_err and not timed_out:
                return True, marker_line[-1], ""

            if fatal_err:
                last_err = fatal_err[0]
            elif timed_out:
                last_err = f"local hard timeout after {exec_timeout + 12}s"
            else:
                tail = " | ".join(l for l in all_lines[-4:] if l)
                last_err = f"rc={proc.returncode}: {tail}"

            print(
                f"[colab_pack] Short exec failed (attempt {attempt}/{retries}): {last_err}",
                file=sys.stderr,
                flush=True,
            )
            if attempt < retries:
                time.sleep(min(2.0 * attempt, 6.0))
        finally:
            pathlib.Path(tmp_path).unlink(missing_ok=True)

    return False, "", last_err


def _pack_paths(paths: list[str]) -> tuple[str, int, int]:
    if not paths:
        return "", 0, 0
    buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for arg in paths:
            p = pathlib.Path(arg)
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix in (".cuh", ".cu", ".hpp", ".cpp", ".h", ".py", ".txt", ".json", ".toml", ".md"):
                        tar.add(child, arcname=child.as_posix())
                        count += 1
            elif p.is_file():
                tar.add(p, arcname=p.as_posix())
                count += 1
            else:
                raise FileNotFoundError(f"Pack path not found: {arg}")
    raw = buf.getvalue()
    return base64.b64encode(raw).decode("ascii"), count, len(raw)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hang-proof detached Colab runner + repo bundler.")
    parser.add_argument("--poll-interval", type=float, default=3.0, help="Seconds between short log polls.")
    parser.add_argument("--exec-timeout", type=int, default=45, help="Hard timeout (s) for each short colab exec call.")
    parser.add_argument("--idle-timeout", type=int, default=600, help="Abort if remote produces zero new bytes for this long (s).")
    parser.add_argument("session", help="Colab session name (e.g. l4dev).")
    parser.add_argument("runner_py", help="Local Python script to run detached on Colab.")
    parser.add_argument("paths", nargs="*", help="Optional local files/dirs to extract into /content/l4-engine.")
    args = parser.parse_args()

    runner_src = pathlib.Path(args.runner_py).read_text(encoding="utf-8")
    runner_b64 = base64.b64encode(runner_src.encode("utf-8")).decode("ascii")
    tar_b64, file_count, tar_len = _pack_paths(args.paths)

    job_id = f"l4job_{int(time.time())}_{os.getpid()}"
    pid_path = f"/tmp/{job_id}.pid"
    py_path = f"/tmp/{job_id}.py"
    run_path = f"/tmp/{job_id}_run.py"
    wrap_path = f"/tmp/{job_id}_wrap.py"
    log_path = f"/tmp/{job_id}.log"
    rc_path = f"/tmp/{job_id}.rc"

    run_src = (
        "import os, subprocess\n"
        f"with open({log_path!r}, 'wb', buffering=0) as lf:\n"
        f"    p = subprocess.Popen(['python3', '-u', {py_path!r}], stdout=lf, stderr=subprocess.STDOUT)\n"
        "    rc = p.wait()\n"
        f"with open({rc_path + '.tmp'!r}, 'w', encoding='utf-8') as rf:\n"
        "    rf.write(str(rc))\n"
        f"os.replace({rc_path + '.tmp'!r}, {rc_path!r})\n"
    )
    wrap_src = (
        "import subprocess\n"
        f"p = subprocess.Popen(['python3', '-u', {run_path!r}], "
        "stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, "
        "start_new_session=True, close_fds=True)\n"
        f"with open({pid_path!r}, 'w', encoding='utf-8') as pf:\n"
        "    pf.write(str(p.pid))\n"
    )

    submit_script = (
        "import base64, io, json, os, pathlib, subprocess, tarfile\n"
        f"pid_path = {pid_path!r}\n"
        "if not os.path.exists(pid_path):\n"
        f"    tar_b64 = {tar_b64!r}\n"
        "    if tar_b64:\n"
        "        pathlib.Path('/content/l4-engine').mkdir(parents=True, exist_ok=True)\n"
        "        with tarfile.open(fileobj=io.BytesIO(base64.b64decode(tar_b64)), mode='r:gz') as tf:\n"
        "            tf.extractall('/content/l4-engine')\n"
        f"    with open({py_path!r}, 'wb') as f:\n"
        f"        f.write(base64.b64decode({runner_b64!r}))\n"
        f"    with open({run_path!r}, 'w', encoding='utf-8') as f:\n"
        f"        f.write({run_src!r})\n"
        f"    with open({wrap_path!r}, 'w', encoding='utf-8') as f:\n"
        f"        f.write({wrap_src!r})\n"
        f"    subprocess.run(['python3', {wrap_path!r}], check=True)\n"
        "pid = int(pathlib.Path(pid_path).read_text(encoding='utf-8').strip())\n"
        f"print('@@LAUNCHED ' + json.dumps({{'pid': pid, 'files': {file_count}, 'bytes': {tar_len}}}), flush=True)\n"
    )

    ok, line, err = _run_short_colab_exec(
        args.session, submit_script, "@@LAUNCHED ", exec_timeout=max(args.exec_timeout, 60), retries=4
    )
    if not ok:
        print(f"[colab_pack] Failed to launch detached job on {args.session}: {err}", file=sys.stderr, flush=True)
        sys.exit(2)

    meta = json.loads(line[len("@@LAUNCHED "):])
    if file_count > 0:
        print(
            f"[colab_pack] Packed {meta['files']} files ({meta['bytes']} B gz) & launched detached job {job_id} (pid={meta['pid']})",
            flush=True,
        )
    else:
        print(f"[colab_pack] Launched detached job {job_id} (pid={meta['pid']})", flush=True)

    offset = 0
    last_activity = time.monotonic()
    chunk_limit = 65536

    while True:
        poll_script = f"""
import base64, json, os, pathlib

job_id = {job_id!r}
off = {offset}
limit = {chunk_limit}
log_path = f'/tmp/{{job_id}}.log'
rc_path  = f'/tmp/{{job_id}}.rc'
pid_path = f'/tmp/{{job_id}}.pid'

data = b''
more = False
if os.path.exists(log_path):
    sz = os.path.getsize(log_path)
    if sz > off:
        with open(log_path, 'rb') as f:
            f.seek(off)
            data = f.read(limit)
        off += len(data)
        more = (sz > off)

rc = None
if os.path.exists(rc_path):
    rc = int(pathlib.Path(rc_path).read_text(encoding='utf-8').strip())

alive = False
if rc is None and os.path.exists(pid_path):
    pid = int(pathlib.Path(pid_path).read_text(encoding='utf-8').strip())
    stat_p = f'/proc/{{pid}}/stat'
    if os.path.exists(stat_p):
        try:
            st = pathlib.Path(stat_p).read_text(encoding='utf-8').split()
            alive = (len(st) > 2 and st[2] != 'Z')
        except Exception:
            alive = False

if rc is not None and not more:
    for suf in ('.pid', '.py', '_run.py', '_wrap.py', '.log', '.rc'):
        try:
            os.unlink(f'/tmp/{{job_id}}{{suf}}')
        except OSError:
            pass

print('@@POLL ' + json.dumps({{
    'off': off,
    'b64': base64.b64encode(data).decode('ascii'),
    'more': more,
    'rc': rc,
    'alive': alive,
}}), flush=True)
"""
        ok, pline, perr = _run_short_colab_exec(
            args.session, poll_script, "@@POLL ", exec_timeout=args.exec_timeout, retries=4
        )
        if not ok:
            print(f"[colab_pack] Polling aborted for {job_id}: {perr}", file=sys.stderr, flush=True)
            sys.exit(3)

        st = json.loads(pline[len("@@POLL "):])
        chunk = base64.b64decode(st["b64"]) if st["b64"] else b""
        if chunk:
            sys.stdout.write(chunk.decode("utf-8", errors="replace"))
            sys.stdout.flush()
            offset = st["off"]
            last_activity = time.monotonic()

        if st["rc"] is not None and not st["more"]:
            rc = int(st["rc"])
            print(f"[colab_pack] Remote job {job_id} finished (rc={rc})", flush=True)
            sys.exit(rc)

        if st["rc"] is None and not st["alive"] and not st["more"]:
            print(f"[colab_pack] Remote job {job_id} died unexpectedly without exit code (possible OOM/SIGKILL)", file=sys.stderr, flush=True)
            sys.exit(137)

        if time.monotonic() - last_activity > args.idle_timeout:
            print(f"[colab_pack] Idle timeout ({args.idle_timeout}s with no new output) for {job_id}", file=sys.stderr, flush=True)
            sys.exit(124)

        if not st["more"]:
            time.sleep(args.poll_interval)


if __name__ == "__main__":
    main()
