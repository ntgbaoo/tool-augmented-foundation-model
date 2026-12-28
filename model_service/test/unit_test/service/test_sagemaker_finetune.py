import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from PIL import Image


def _install_pandas_stub() -> MagicMock:
    pandas = MagicMock()
    sys.modules['pandas'] = pandas
    return pandas


pandas_stub = _install_pandas_stub()

from model_service.src.service.model.model_definition.efficientnet import (  # noqa: E402
    sagemaker_finetune,
)


class _FakeRows:
    def __init__(self, records: list[dict[str, str]]) -> None:
        self._records = records
        self.iloc = self

    def __len__(self) -> int:
        return len(self._records)

    def __getitem__(self, index):
        if index == 'label':
            return self.label
        return self._records[index]

    def __iter__(self):
        return iter(self._records)

    @property
    def label(self) -> '_FakeLabelColumn':
        return _FakeLabelColumn([row['label'] for row in self._records])


class _FakeLabelColumn:
    def __init__(self, labels: list[str]) -> None:
        self._labels = labels

    def unique(self) -> list[str]:
        return list(dict.fromkeys(self._labels))


def test_csv_image_dataset_reads_labels_and_images(tmp_path: Path) -> None:
    dataset_root = tmp_path / 'dataset'
    images = dataset_root / 'images'
    images.mkdir(parents=True)
    Image.new('RGB', (2, 2), 'red').save(images / 'cat.png')
    pandas_stub.read_csv.return_value = _FakeRows(
        [{'filename': 'cat.png', 'label': 'cat'}]
    )
    processor = MagicMock(
        return_value={'pixel_values': MagicMock(squeeze=lambda *_: 'pixels')}
    )

    dataset = sagemaker_finetune.CsvImageDataset(dataset_root, processor)
    item = dataset[0]

    assert len(dataset) == 1
    assert dataset.label2id == {'cat': 0}
    assert item['labels'] == 0
    assert item['pixel_values'] == 'pixels'


def test_main_trains_and_saves_model(tmp_path: Path, monkeypatch) -> None:
    train_dir = tmp_path / 'train'
    base_dir = tmp_path / 'base'
    model_dir = tmp_path / 'model'
    train_dir.mkdir()
    base_dir.mkdir()
    monkeypatch.setenv('SM_CHANNEL_TRAINING', str(train_dir))
    monkeypatch.setenv('SM_CHANNEL_MODEL', str(base_dir))
    monkeypatch.setenv('SM_MODEL_DIR', str(model_dir))
    monkeypatch.setattr(sys, 'argv', ['sagemaker_finetune.py', '--epochs', '1'])

    processor = MagicMock()
    dataset = SimpleNamespace(label2id={'cat': 0})
    model = MagicMock()
    trainer = MagicMock()

    with (
        patch.object(
            sagemaker_finetune.AutoImageProcessor,
            'from_pretrained',
            return_value=processor,
        ),
        patch.object(
            sagemaker_finetune,
            'CsvImageDataset',
            return_value=dataset,
        ),
        patch.object(
            sagemaker_finetune.AutoModelForImageClassification,
            'from_pretrained',
            return_value=model,
        ),
        patch.object(
            sagemaker_finetune,
            'Trainer',
            return_value=trainer,
        ) as trainer_cls,
        patch.object(sagemaker_finetune, 'TrainingArguments') as training_args,
    ):
        sagemaker_finetune.main()

    trainer.train.assert_called_once()
    model.save_pretrained.assert_called_once_with(model_dir)
    processor.save_pretrained.assert_called_once_with(model_dir)
    trainer_cls.assert_called_once()
    training_args.assert_called_once()
