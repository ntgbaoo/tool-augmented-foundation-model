import tarfile
from pathlib import Path

_IGNORED_EXTRACT_NAMES = frozenset({'.DS_Store', '__MACOSX'})


def extract_archive(archive: tarfile.TarFile, extract_dir: Path) -> None:
    r"""Extract ``archive`` into ``extract_dir``.

    Args:
        archive: Open tar archive.
        extract_dir: Destination directory.
    """
    try:
        archive.extractall(extract_dir, filter='data')
    except TypeError:
        archive.extractall(extract_dir)


def resolve_extracted_weights_dir(extract_dir: Path) -> Path:
    r"""Return the directory that holds extracted model files.

    Archives sometimes wrap weights in a single nested folder. This walks
    through those wrappers and stops when the current directory contains
    files or more than one child directory.

    Args:
        extract_dir: Directory that received the extracted archive.

    Returns:
        Path: Directory that should be treated as the model-weight root.
    """
    current = extract_dir
    while True:
        entries = [
            path
            for path in current.iterdir()
            if path.name not in _IGNORED_EXTRACT_NAMES and not path.name.startswith('.')
        ]
        files = [path for path in entries if path.is_file()]
        directories = [path for path in entries if path.is_dir()]
        if files or len(directories) != 1:
            return current
        current = directories[0]
