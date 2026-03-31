import torch.nn as nn
import torch.nn.functional as F
import timm
from models.spectrogram import Spectrogram
import torch


class SpectrogramClassifier(nn.Module):
    def __init__(self, backbone_name: str, spec_cfg, num_classes: int, freeze_backbone: bool = False, pretrained: bool = False):
        super().__init__()

        self.feature_extractor = timm.create_model(
            model_name=backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        self.freeze_backbone = freeze_backbone

        # Freeze backbone
        if self.freeze_backbone:
            self.feature_extractor.eval()
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        self.mel_spec = Spectrogram(spec_cfg)
        in_features = self.feature_extractor.num_features
        self.classifier = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor):
        """
        x:
            (T,)   -> single waveform
            (B, T) -> batch of waveforms

        returns:
            logits: (num_classes,) or (B, num_classes)
        """
        spec = self.mel_spec(x)   # (C, H, W) or (B, C, H, W)

        squeeze = False
        if spec.dim() == 3:
            spec = spec.unsqueeze(0)   # (1, C, H, W)
            squeeze = True

        if self.freeze_backbone:
            with torch.no_grad():
                features = self.feature_extractor(spec)   # (B, D)
        else:
            features = self.feature_extractor(spec)
        logits = self.classifier(features)        # (B, num_classes)

        if squeeze:
            logits = logits.squeeze(0)

        return logits
