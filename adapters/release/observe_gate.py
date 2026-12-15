"""Call the installed public selector on raw mono PCM16LE. We receive no predictions."""
from hashlib import sha256
from importlib import metadata
import inspect
import json
from pathlib import Path
import platform
import sys
import zipfile

import torch
import torch2fmodel as product


def main():
    dist = metadata.distribution("torch2fmodel")
    wheel = Path(sys.argv[1])
    module = Path(inspect.getfile(product.mcgill_frames)).resolve()
    owned = {dist.locate_file(file).resolve() for file in dist.files or []}
    if not sys.flags.isolated or sys.byteorder != "little" or dist.version != "0.9.0":
        raise RuntimeError("Expected isolated little-endian run with torch2fmodel 0.9.0")
    with zipfile.ZipFile(wheel) as archive:
        for source in [Path(product.__file__).resolve(), module]:
            name = f"torch2fmodel/{source.name}"
            if (source not in owned or not source.is_relative_to(Path(sys.prefix).resolve())
                    or source.read_bytes() != archive.read(name)):
                raise RuntimeError(f"Installed {source} does not match {wheel}")
    torch.set_num_threads(1)
    rows = []
    while pcm := sys.stdin.buffer.read(10):
        reference = torch.frombuffer(bytearray(pcm), dtype=torch.int16).view(1, 5)
        digest = sha256(bytes(reference.untyped_storage())).hexdigest()
        result = product.mcgill_frames(reference)
        rows.append(dict(pcm_sha256=digest, bounds=result.bounds, frames=result.frames.tolist()))
    print(json.dumps(dict(wheel_sha256=sha256(wheel.read_bytes()).hexdigest(), rows=rows,
                          module=str(module), module_sha256=sha256(module.read_bytes()).hexdigest(),
                          python=platform.python_version(), torch=torch.__version__, device="cpu")))


if __name__ == "__main__":
    main()
