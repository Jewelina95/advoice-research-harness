import os
import socket
import sys
from pathlib import Path

os.umask(0o077)
for key in list(os.environ):
    if key.startswith(("ADVOICE_", "OPENAI_", "ANTHROPIC_", "HF_")):
        os.environ.pop(key)
os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", HF_HUB_OFFLINE="1")


def block(event, args):
    if event.startswith("socket.") or event in {
        "subprocess.Popen",
        "os.system",
        "os.exec",
        "os.posix_spawn",
    }:
        raise PermissionError("Offline execution only")


try:
    with socket.socket() as test:
        test.bind(("127.0.0.1", 0))
except PermissionError:
    pass
else:
    raise SystemExit("Network sandbox not active. Refusing to read data.")
sys.addaudithook(block)
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from advoice.capacity.station import main

main()
