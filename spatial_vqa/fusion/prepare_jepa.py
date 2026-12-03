import argparse
from pathlib import Path
import shutil
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

from .backbones import JEPA_CACHE, JEPA_NAME, JEPA_REVISION, JEPA_SHA256, JEPA_SOURCE_FILES, JEPA_URL, verify_file


def install_file(url, destination, digest):
    if destination.is_file():
        verify_file(destination, digest)
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        with urlopen(url, timeout=120) as response, temporary.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=8 * 1024 * 1024)
        verify_file(temporary, digest)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description="Install the pinned V-JEPA 2.1 encoder")
    parser.add_argument("--output-dir", type=Path, default=JEPA_CACHE)
    destination = parser.parse_args().output_dir.expanduser()
    base = f"https://raw.githubusercontent.com/facebookresearch/vjepa2/{JEPA_REVISION}/"
    source_files = dict(JEPA_SOURCE_FILES)
    source_files["LICENSE"] = "cf9b17822d1fcd4ff32ccbe14183386fb3adf6f2ff92dc184130823f7fc28173"
    source_files["APACHE-LICENSE"] = "a41e2fae9915ae56028f8dbd0bf27995f1907613cbcd2d81a61b010ad34e9fe9"
    for relative, digest in source_files.items():
        install_file(base + relative, destination / "source" / relative, digest)
    install_file(JEPA_URL, destination / JEPA_NAME, JEPA_SHA256)
    print(destination.resolve())


if __name__ == "__main__":
    main()
