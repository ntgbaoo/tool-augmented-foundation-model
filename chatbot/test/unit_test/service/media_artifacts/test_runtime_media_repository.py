from datetime import datetime, timezone
from uuid import uuid4

from chatbot.src.dto.request.media import AudioMedia, CsvMedia, ImageMedia, MediaKind
from chatbot.src.model.media_model import MediaModel
from chatbot.src.service.media_artifacts.runtime_media_repository import (
    RuntimeMediaRepository,
)


def _media_model(kind: MediaKind, content_type: str, data: bytes) -> MediaModel:
    return MediaModel(
        request_media_id=str(uuid4()),
        prompt_request_id=str(uuid4()),
        content_type=content_type,
        data=data,
        kind=kind,
        created_at=datetime.now(timezone.utc),
    )


def test_add_returns_runtime_media_id() -> None:
    repository = RuntimeMediaRepository()
    media = ImageMedia(content_type='image/png', data=b'png-bytes')

    media_id = repository.add(media)

    assert media_id == 'image_0'
    assert repository.get(media_id) == media


def test_ids_returns_added_ids() -> None:
    repository = RuntimeMediaRepository()
    repository.add(
        ImageMedia(content_type='image/png', data=b'first'),
    )
    repository.add(
        ImageMedia(content_type='image/jpeg', data=b'second'),
    )

    assert repository.ids() == ['image_0', 'image_1']


def test_get_returns_none_for_missing_id() -> None:
    repository = RuntimeMediaRepository()

    assert repository.get('missing') is None


def test_from_media_models_builds_image_repository() -> None:
    media_model = _media_model(MediaKind.IMAGE, 'image/png', b'png-bytes')

    repository = RuntimeMediaRepository.from_media_models([media_model])

    assert repository.ids() == ['image_0']
    media = repository.get('image_0')
    assert isinstance(media, ImageMedia)
    assert media.content_type == 'image/png'
    assert media.data == b'png-bytes'


def test_from_media_models_supports_multiple_kinds() -> None:
    image_model = _media_model(MediaKind.IMAGE, 'image/png', b'png-bytes')
    csv_model = _media_model(MediaKind.CSV, 'text/csv', b'name,value\na,1')

    repository = RuntimeMediaRepository.from_media_models([image_model, csv_model])

    assert repository.ids() == ['image_0', 'csv_1']
    assert isinstance(repository.get('image_0'), ImageMedia)
    assert isinstance(repository.get('csv_1'), CsvMedia)


def test_from_media_models_returns_empty_repository_for_no_media() -> None:
    repository = RuntimeMediaRepository.from_media_models([])

    assert repository.ids() == []


def test_from_media_models_builds_audio_repository() -> None:
    media_model = _media_model(MediaKind.AUDIO, 'audio/mpeg', b'mp3-bytes')

    repository = RuntimeMediaRepository.from_media_models([media_model])

    assert repository.ids() == ['audio_0']
    media = repository.get('audio_0')
    assert isinstance(media, AudioMedia)
    assert media.content_type == 'audio/mpeg'
    assert media.data == b'mp3-bytes'


def test_get_media_ids_by_kind_returns_matching_ids() -> None:
    repository = RuntimeMediaRepository()
    repository.add(
        ImageMedia(content_type='image/png', data=b'png-bytes'),
    )
    repository.add(
        AudioMedia(content_type='audio/mpeg', data=b'mp3-bytes'),
    )
    repository.add(
        CsvMedia(content_type='text/csv', data=b'name,value\na,1'),
    )

    assert repository.get_media_ids_by_kind(MediaKind.IMAGE) == ['image_0']
    assert repository.get_media_ids_by_kind(MediaKind.AUDIO) == ['audio_1']
    assert repository.get_media_ids_by_kind(MediaKind.CSV) == ['csv_2']


def test_get_media_ids_by_kind_returns_empty_when_no_match() -> None:
    repository = RuntimeMediaRepository()
    repository.add(
        ImageMedia(content_type='image/png', data=b'png-bytes'),
    )

    assert repository.get_media_ids_by_kind(MediaKind.AUDIO) == []
