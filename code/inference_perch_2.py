

import os
from warnings import filterwarnings

filterwarnings("ignore")

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import tensorflow as tf
from pathlib import Path
import time
import librosa
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score
from ast import literal_eval
from logging import getLogger
import logging
from tqdm import tqdm

logging.basicConfig(level=logging.INFO)
logger = getLogger("PerchInference")

class Config:
    model_path = Path("/home/hotson/kaggle_work/birdclef-2026/perch2_model")
    train_add_df = Path("/home/hotson/kaggle_work/birdclef-2026/Data/training_data/train_add_df.csv")
    tax_df = Path("/home/hotson/kaggle_work/birdclef-2026/Data/competition-data/taxonomy.csv")

class SpectrogramConfig:
    channels = 3
    top_db = 80
    sample_rate = int(32e3)
    n_fft = 2048
    hop_length = 512
    n_mels = 256
    fmin = 20.0
    fmax = 16000.0
    mel_scale = "htk"
    pad_mode = "constant"
    power = 2.0
    norm = "slaney"
    center = True
    image_shape = (256, 256)
    clip_duration = 5


class PerchModel:
    def __init__(self, model_path: Path, tax_df: pd.DataFrame = None):
        self.model = tf.saved_model.load(model_path)
        self.infer_fn = self.model.signatures['serving_default']
        self.classes = tax_df.primary_label.values.tolist() if tax_df is not None else []
        self.label_mapper = {label: idx for idx, label in enumerate(self.classes)}
        self.perch_mapper = self._get_class_mappings(model_path, tax_df)

    def _get_class_mappings(self, model_path: Path, tax_df: pd.DataFrame = None) -> dict:
        perch_classes = pd.read_csv(model_path / "assets/perch_v2_ebird_classes.csv")['ebird2021'].values.tolist()
        perch_labels = pd.read_csv(model_path / "assets/labels.csv")['inat2024_fsd50k'].values.tolist()

        class_mapper = {}
        for idx, row in tqdm(tax_df.iterrows(), total = len(tax_df), desc="Mapping classes"):
            primary_label = str(row['primary_label']).strip().lower()
            found = False
            for col in ("primary_label", "inat_taxon_id", "scientific_name", "common_name"):
                if found:
                    break

                class_info = str(row[col]).strip().lower()
                for idx, (p_class, p_label) in enumerate(zip(perch_classes, perch_labels)):
                    p_class = str(p_class).strip().lower()
                    p_label = str(p_label).strip().lower()

                    if class_info in p_class or class_info in p_label:
                        class_mapper[primary_label] = idx
                        found = True
                        break

        total_classes = tax_df['primary_label'].nunique()
        print("Mapped classes:", len(class_mapper), "/", total_classes)
        print("Found mappings %:", len(class_mapper) / total_classes * 100)
        return class_mapper

    def predict(self, audio: np.ndarray) -> np.ndarray: # (1, 14795)
        input_tensor = tf.convert_to_tensor(audio[None, :], dtype=tf.float32)
        output = self.infer_fn(inputs=input_tensor)
        return output['label'].numpy()[0]  # Adjust key as needed

    def get_embeddings(self, audio: np.ndarray) -> np.ndarray: # (1, 1536)
        input_tensor = tf.convert_to_tensor(audio[None, :], dtype=tf.float32)
        output = self.infer_fn(inputs=input_tensor)
        return output['embedding'].numpy()[0]  # Adjust key as needed
    
    def get_spectrogram(self, audio: np.ndarray) -> np.ndarray: # (1, 500, 128)
        input_tensor = tf.convert_to_tensor(audio[None, :], dtype=tf.float32)
        output = self.infer_fn(inputs=input_tensor)
        return output['spectrogram'].numpy()[0]  # Adjust key as needed
    
    def get_spatial_features(self, audio: np.ndarray) -> np.ndarray: # (1, 16, 4, 1536)
        input_tensor = tf.convert_to_tensor(audio[None, :], dtype=tf.float32)
        output = self.infer_fn(inputs=input_tensor)
        return output['spatial_features'].numpy()[0]  # Adjust key as needed
    
    def get_output_keys(self) -> list:
        return list(self.infer_fn.structured_outputs.keys())
    
    def get_comp_labels(self, preds: np.ndarray | list) -> list:
        if isinstance(preds, np.ndarray):
            preds = preds.tolist()

        comp_labels = [(class_name, 0.0) for class_name in self.classes]
        for comp_class, perch_idx in self.perch_mapper.items():
            comp_labels[self.label_mapper[comp_class]] = (comp_class, preds[perch_idx])
        return comp_labels
        

################### Competition metric ###################
def competition_metric(y_preds: np.ndarray, y_true: np.ndarray) -> float:
    # ensure binary targets
    y_true = (y_true > 0).astype(float)

    # valid classes: at least one positive AND one negative
    valid = np.logical_and(
        y_true.sum(axis=0) > 0,
        y_true.sum(axis=0) < len(y_true)
    )

    if not valid.any():
        return 0.0

    return float(
        roc_auc_score(
            y_true[:, valid],
            y_preds[:, valid],
            average="macro"
        )
    )


if __name__ == "__main__":
    ################### Loading Training Data ###################
    train_add_df = pd.read_csv(Config.train_add_df)
    train_add_df['labels'] = train_add_df['labels'].apply(literal_eval)
    train_add_df = train_add_df.groupby('audio_path').agg(list).reset_index()[['audio_path', 'labels']].reset_index(drop = True)

    logger.info(f"Loaded training data: {len(train_add_df)} samples.")
    logger.info(train_add_df.shape)

    tax_df = pd.read_csv(Config.tax_df)
    logger.info(f"Loaded taxonomy data: {tax_df.shape} samples.")

    ################### Loading Perch v2 CPU model ###################
    model = PerchModel(Config.model_path, tax_df)
    infer_fn = model.infer_fn
    output_keys = model.get_output_keys()
    logger.info(model.perch_mapper)

    ################### Validating Mappings ###################
    finder = {}
    for cls, idx in model.perch_mapper.items():
        finder[idx] = finder.get(idx, 0) + 1
        if finder[idx] > 1:
            raise Exception(f"Class: {idx} has more than 1 mapping!")
        
    logger.info(f"Loaded Perch v2 CPU model from {Config.model_path}. Output keys: {output_keys}")

    ################### Inference and Evaluation ###################
    y_trues = []
    y_preds = []

    classes = tax_df.primary_label.values.tolist()
    req_samples = SpectrogramConfig.sample_rate * SpectrogramConfig.clip_duration

    score = 0.0
    for idx, row in tqdm(train_add_df.iterrows(), total=len(train_add_df)):
        file_path = row['audio_path']
        labels = row['labels']
        
        # Load audio
        audio, sr = librosa.load(file_path, sr=SpectrogramConfig.sample_rate)
        
        for i in range(0, len(audio), req_samples):
            one_hot_labels = [0.0 for _ in range(len(classes))]
            for label in labels[idx]:
                one_hot_labels[model.label_mapper[label]] = 1.0

            audio_chunk = audio[i:i + req_samples]
            # Pad or trim to 5 seconds
            if len(audio_chunk) < req_samples:
                audio_chunk = np.pad(audio_chunk, (0, req_samples - len(audio_chunk)), mode='constant')

            # Run inference
            perch_preds = model.predict(audio=audio_chunk)
            comp_preds = model.get_comp_labels(perch_preds)

            comp_score = competition_metric(np.array(comp_preds), np.array(one_hot_labels))
            print(comp_preds)
            exit(0)

