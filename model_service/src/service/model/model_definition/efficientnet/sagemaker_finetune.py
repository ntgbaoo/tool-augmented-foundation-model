import argparse
import os
from pathlib import Path

import pandas as pd
from PIL import Image
from torch.utils.data import Dataset
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    Trainer,
    TrainingArguments,
)


class CsvImageDataset(Dataset):
    """Image classification dataset backed by ``labels.csv`` and an ``images/`` folder."""

    def __init__(self, root: Path, processor):
        """Load labels and build a label-to-id map.

        Args:
            root: Dataset directory that contains ``labels.csv`` and ``images/``.
            processor: Hugging Face image processor used to encode each image.
        """
        self.root = root
        self.rows = pd.read_csv(root / 'labels.csv')
        self.processor = processor
        labels = sorted(self.rows['label'].unique())
        self.label2id = {name: i for i, name in enumerate(labels)}

    def __len__(self) -> int:
        """Return the number of labeled images."""
        return len(self.rows)

    def __getitem__(self, index: int):
        """Return one processed image and its integer label.

        Args:
            index: Row index in ``labels.csv``.

        Returns:
            dict: Processor tensors plus a ``labels`` entry.
        """
        row = self.rows.iloc[index]
        image = Image.open(self.root / 'images' / row['filename']).convert('RGB')
        item = self.processor(images=image, return_tensors='pt')
        item = {k: v.squeeze(0) for k, v in item.items()}
        item['labels'] = self.label2id[row['label']]
        return item


def main() -> None:
    """Fine-tune EfficientNet-B0 from SageMaker training and model channels."""
    parser = argparse.ArgumentParser()
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--learning_rate', type=float, default=1e-4)
    parser.add_argument('--batch_size', type=int, default=16)
    args, _ = parser.parse_known_args()

    train_dir = Path(os.environ['SM_CHANNEL_TRAINING'])
    base_dir = Path(os.environ['SM_CHANNEL_MODEL'])
    model_dir = Path(os.environ['SM_MODEL_DIR'])

    processor = AutoImageProcessor.from_pretrained(base_dir)
    dataset = CsvImageDataset(train_dir, processor)
    id2label = {i: name for name, i in dataset.label2id.items()}
    model = AutoModelForImageClassification.from_pretrained(
        base_dir,
        num_labels=len(id2label),
        id2label=id2label,
        label2id=dataset.label2id,
        ignore_mismatched_sizes=True,
    )
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir='/opt/ml/output',
            num_train_epochs=args.epochs,
            learning_rate=args.learning_rate,
            per_device_train_batch_size=args.batch_size,
            save_strategy='no',
            report_to=[],
        ),
        train_dataset=dataset,
    )
    trainer.train()
    model.save_pretrained(model_dir)
    processor.save_pretrained(model_dir)


if __name__ == '__main__':
    main()
