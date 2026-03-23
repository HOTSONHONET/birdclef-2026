import torch.nn as nn
import torch.nn.functional as F
import timm
from models.spectrogram import Spectrogram
import torch

class TwoHeadSpectrogramClassifier(nn.Module):
    def __init__(
        self,
        backbone_name: str,
        spec_cfg,
        num_classes: int,
        head_dim: int = 512,
        freeze_backbone: bool = False,
        pretrained: bool = True,
    ):
        super().__init__()

        self.sample_rate = spec_cfg.sample_rate
        self.segment_seconds = 5
        self.segment_len = self.sample_rate * self.segment_seconds

        self.mel_spec = Spectrogram(spec_cfg)
        self.freeze_backbone = freeze_backbone
        self.feature_extractor = timm.create_model(
            model_name=backbone_name,
            pretrained=pretrained,
            num_classes=0,
            global_pool="avg",
        )
        # Freeze backbone
        if self.freeze_backbone:
            self.feature_extractor.eval()
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

        in_features = self.feature_extractor.num_features

        self.first_head = nn.Linear(in_features, head_dim)
        self.last_head = nn.Linear(in_features, head_dim)

        self.classifier = nn.Linear(head_dim * 2, num_classes)
    
    def _extract_segment(self, x: torch.Tensor, which: str) -> torch.Tensor:
        """
        x:
            (B, T)

        returns:
            (B, segment_len)
        """
        B, T = x.shape

        if T < self.segment_len:
            reps = (self.segment_len + T - 1) // T
            x = x.repeat(1, reps)
            T = x.shape[1]

        if which == "first":
            return x[:, :self.segment_len]
        elif which == "last":
            return x[:, -self.segment_len:]
        else:
            raise ValueError(f"Unknown segment type: {which}")
    
    def _encode_waveform(self, x_seg: torch.Tensor) -> torch.Tensor:
        """
        x_seg:
            (B, T_seg)

        returns:
            (B, D)
        """
        spec = self.mel_spec(x_seg)          # (B, C, H, W)

        if self.freeze_backbone:
            with torch.no_grad():
                features = self.feature_extractor(spec)   # (B, D)
        else:
            features = self.feature_extractor(spec) # (B, D)
        return features
    
    def forward_features(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        x:
            (T,) or (B, T)

        returns dict with intermediate tensors
        """
        squeeze = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze = True

        first_seg = self._extract_segment(x, which="first")
        last_seg = self._extract_segment(x, which="last")

        first_feat = self._encode_waveform(first_seg)   # (B, D)
        last_feat = self._encode_waveform(last_seg)     # (B, D)

        first_proj = self.first_head(first_feat)        # (B, head_dim)
        last_proj = self.last_head(last_feat)           # (B, head_dim)

        fused = torch.cat([first_proj, last_proj], dim=-1)  # (B, 2*head_dim)
        logits = self.classifier(fused)                     # (B, num_classes)

        if squeeze:
            first_seg = first_seg.squeeze(0)
            last_seg = last_seg.squeeze(0)
            first_feat = first_feat.squeeze(0)
            last_feat = last_feat.squeeze(0)
            first_proj = first_proj.squeeze(0)
            last_proj = last_proj.squeeze(0)
            fused = fused.squeeze(0)
            logits = logits.squeeze(0)

        return {
            "first_seg": first_seg,
            "last_seg": last_seg,
            "first_feat": first_feat,
            "last_feat": last_feat,
            "first_proj": first_proj,
            "last_proj": last_proj,
            "fused": fused,
            "logits": logits,
        }

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_features(x)["logits"]
