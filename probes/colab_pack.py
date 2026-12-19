"""Helper to bundle local repo tree into a single colab exec Python runner (avoids multi-file upload TLS flakes)."""
import base64
import io
import pathlib
import subprocess
import sys
import tarfile
import tempfile


def main():
    if len(sys.argv) < 4:
        print("Usage: python probes/colab_pack.py <session> <runner_py> <path1> [path2 ...]")
        sys.exit(2)
    session = sys.argv[1]
    runner_py = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")

    buf = io.BytesIO()
    count = 0
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for arg in sys.argv[3:]:
            p = pathlib.Path(arg)
            if p.is_dir():
                for child in sorted(p.rglob("*")):
                    if child.is_file() and child.suffix in (".cuh", ".cu", ".hpp", ".cpp", ".h", ".py", ".txt"):
                        tar.add(child, arcname=child.as_posix())
                        count += 1
            elif p.is_file():
                tar.add(p, arcname=p.as_posix())
                count += 1

    tar_len = len(buf.getvalue())
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    bundled = (
        "import base64, io, tarfile, pathlib\n"
        "pathlib.Path('/content/l4-engine').mkdir(parents=True, exist_ok=True)\n"
        f"_TAR = base64.b64decode('{b64}')\n"
        "with tarfile.open(fileobj=io.BytesIO(_TAR), mode='r:gz') as _t:\n"
        "    _t.extractall('/content/l4-engine')\n"
        f"print('[pack] Extracted {count} files ({tar_len} bytes gz) into /content/l4-engine', flush=True)\n\n"
        + runner_py
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(bundled)
        tmp_path = tf.name
    try:
        cmd = ["colab", "exec", "-s", session, "--timeout", "900", "-f", tmp_path]
        res = subprocess.run(cmd)
        sys.exit(res.returncode)
    finally:
        pathlib.Path(tmp_path).unlink(missing_ok=True)


if __name__ == "__main__":
    main()
