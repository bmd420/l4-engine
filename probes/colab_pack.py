"""Helper to bundle local C++/CUDA files into a single colab exec Python runner (avoids multi-file upload TLS flakes)."""
import base64
import json
import pathlib
import subprocess
import sys
import tempfile

def main():
    if len(sys.argv) < 4:
        print("Usage: python probes/colab_pack.py <session> <runner_py> <file1> [file2 ...]")
        sys.exit(2)
    session = sys.argv[1]
    runner_py = pathlib.Path(sys.argv[2]).read_text(encoding="utf-8")
    files = {}
    for f in sys.argv[3:]:
        p = pathlib.Path(f)
        files[p.name] = base64.b64encode(p.read_bytes()).decode("ascii")

    bundled = (
        "import base64, pathlib\n"
        f"_FILES = {json.dumps(files)}\n"
        "for _n, _b in _FILES.items():\n"
        "    pathlib.Path('/content/' + _n).write_bytes(base64.b64decode(_b))\n"
        "print(f'[pack] Wrote {len(_FILES)} files to /content', flush=True)\n\n"
        + runner_py
    )
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(bundled)
        tmp_path = tf.name
    try:
        cmd = ["colab", "exec", "-s", session, "--timeout", "600", "-f", tmp_path]
        res = subprocess.run(cmd)
        sys.exit(res.returncode)
    finally:
        pathlib.Path(tmp_path).unlink(missing_ok=True)

if __name__ == "__main__":
    main()
