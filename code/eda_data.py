import pandas as pd
from pathlib import Path
import seaborn as sns
from matplotlib import pyplot as plt
import torch
import torchaudio
import random
import os
import numpy as np
from pathlib import Path
from ast import literal_eval
from tqdm import tqdm
import librosa

from warnings import filterwarnings
filterwarnings("ignore")
print(torchaudio.__version__)


class Config:
    train_csv = "/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train.csv"
    taxonomy_csv = "/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/taxonomy.csv"
    train_soundscapes = "/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train_soundscapes_labels.csv"
    sample_submission = "/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/sample_submission.csv"
    seed = 42
    train_audios = Path("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train_audio")
    train_add_audios = Path("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train_soundscapes")


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    print("seed set: ", seed)

set_seed(Config.seed)


train_df = pd.read_csv(Config.train_csv)
tax_df = pd.read_csv(Config.taxonomy_csv)
train_add_df = pd.read_csv(Config.train_soundscapes)


class_count = dict([
    (class_name, dict(
        total = 0,
        train_df = dict(
            total = 0,
            primary = 0,
            secondary = 0,
        ),
        additional = 0,
    ))
    for class_name in tax_df.primary_label
])

for class_name in train_df.primary_label:
    class_count[class_name]['train_df']['primary'] += 1
    class_count[class_name]['train_df']['total'] += 1
    class_count[class_name]['total'] += 1

for classes in train_df.secondary_labels:
    for class_name in literal_eval(classes):
        class_count[class_name]['train_df']['secondary'] += 1
        class_count[class_name]['train_df']['total'] += 1
        class_count[class_name]['total'] += 1

for classes in train_add_df.primary_label:
    for class_name in classes.split(";"):
        class_count[class_name]['additional'] += 1
        class_count[class_name]['total'] += 1

tax_df['train_primary_count'] = tax_df['primary_label'].apply(lambda class_name: class_count[class_name]['train_df']['primary'])
tax_df['train_secondary_count'] = tax_df['primary_label'].apply(lambda class_name: class_count[class_name]['train_df']['secondary'])
tax_df['train_soundscapes_count'] = tax_df['primary_label'].apply(lambda class_name: class_count[class_name]['additional'])

tax_df['total_train_count'] = tax_df['train_primary_count'] + tax_df['train_secondary_count']
tax_df['total_count'] = tax_df['train_primary_count'] + tax_df['train_secondary_count'] + tax_df['train_soundscapes_count']


train_audios = Path("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train_audio")
train_soundscapes = Path("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/train_soundscapes")
def get_audio_len(audio_path: str):
    duration_seconds = librosa.get_duration(path=audio_path)
    return duration_seconds

train_df['audio_path'] = train_df.apply(
    lambda row: train_audios / row['filename'],
    axis = 1,
)
train_df['audio_len'] = train_df['audio_path'].apply(
    lambda path: get_audio_len(path),
)

train_df['labels'] = train_df.apply(
    lambda row: [row['primary_label']] + literal_eval(row['secondary_labels']),
    axis = 1,
)

train_add_df['audio_path'] = train_add_df.apply(
    lambda row: train_soundscapes / row['filename'],
    axis = 1,
)
train_add_df['audio_len'] = train_add_df['audio_path'].apply(
    lambda path: get_audio_len(path),
)
train_add_df['labels'] = train_df.apply(
    lambda row: row['primary_label'].split(";"),
    axis = 1,
)

save_dir = Path("/home/hotson/kaggle_work/birdclef-2026/Data/training_data")
save_dir.mkdir(exist_ok=True)

train_df.to_csv(save_dir / "train.csv", index = False)
train_add_df.to_csv(save_dir / "train_add_df.csv", index = False)


