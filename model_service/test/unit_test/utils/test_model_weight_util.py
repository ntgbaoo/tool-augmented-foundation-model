import tarfile
from io import BytesIO
from pathlib import Path

from model_service.src.utils.model_weight_util import (
    extract_archive,
    resolve_extracted_weights_dir,
)


def test_extract_archive_writes_files(tmp_path: Path) -> None:
    archive_path = tmp_path / 'weights.tar.gz'
    source = tmp_path / 'config.json'
    source.write_text('{}', encoding='utf-8')
    with tarfile.open(archive_path, 'w:gz') as archive:
        archive.add(source, arcname='config.json')

    extract_dir = tmp_path / 'extracted'
    extract_dir.mkdir()
    with tarfile.open(archive_path, 'r:gz') as archive:
        extract_archive(archive, extract_dir)

    assert (extract_dir / 'config.json').read_text(encoding='utf-8') == '{}'


def test_resolve_extracted_weights_dir_unwraps_single_folder(tmp_path: Path) -> None:
    nested = tmp_path / 'wrapper' / 'model'
    nested.mkdir(parents=True)
    (nested / 'config.json').write_text('{}', encoding='utf-8')
    (tmp_path / '.DS_Store').write_text('', encoding='utf-8')

    assert resolve_extracted_weights_dir(tmp_path) == nested


def test_resolve_extracted_weights_dir_keeps_root_when_files_exist(
    tmp_path: Path,
) -> None:
    (tmp_path / 'config.json').write_text('{}', encoding='utf-8')
    (tmp_path / 'nested').mkdir()

    assert resolve_extracted_weights_dir(tmp_path) == tmp_path


def test_extract_archive_falls_back_when_filter_is_unsupported(
    tmp_path: Path,
) -> None:
    archive = BytesIO()
    with tarfile.open(fileobj=archive, mode='w:gz') as tar:
        payload = b'weights'
        info = tarfile.TarInfo(name='model.bin')
        info.size = len(payload)
        tar.addfile(info, BytesIO(payload))
    archive.seek(0)

    extract_dir = tmp_path / 'out'
    extract_dir.mkdir()
    with tarfile.open(fileobj=archive, mode='r:gz') as tar:
        original = tar.extractall

        def _extractall(path: Path, filter: str | None = None) -> None:
            if filter is not None:
                raise TypeError('filter unsupported')
            original(path)

        tar.extractall = _extractall  # type: ignore[method-assign]
        extract_archive(tar, extract_dir)

    assert (extract_dir / 'model.bin').read_bytes() == b'weights'
