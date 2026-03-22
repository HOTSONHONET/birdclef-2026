import torch
import torchaudio
import torchvision
import torch.nn as nn


class Spectrogram(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.channels = cfg.channels
        self.top_db = cfg.top_db

        self.mel_transform = torchaudio.transforms.MelSpectrogram(
            sample_rate=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            f_min=cfg.fmin,
            f_max=cfg.fmax,
            mel_scale=cfg.mel_scale,
            pad_mode=cfg.pad_mode,
            power=cfg.power,
            center=cfg.center,
        )

        self.resize = torchvision.transforms.Resize(
            cfg.image_shape,
            interpolation=torchvision.transforms.InterpolationMode.BILINEAR,
            antialias=True,
        )

        # ImageNet normalization stats
        if self.channels == 3:
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32)
        elif self.channels == 1:
            # if using 1-channel backbone adaptation, use average ImageNet stats
            mean = torch.tensor([0.485], dtype=torch.float32)
            std = torch.tensor([0.229], dtype=torch.float32)
        else:
            raise ValueError(f"Unsupported channels={self.channels}. Use 1 or 3.")

        self.register_buffer("imagenet_mean", mean.view(1, self.channels, 1, 1))
        self.register_buffer("imagenet_std", std.view(1, self.channels, 1, 1))

    def power_to_db(self, S):
        amin = 1e-10
        S = torch.nan_to_num(S, nan=amin, posinf=amin, neginf=amin)
        log_spec = 10.0 * torch.log10(S.clamp(min=amin))

        max_val = log_spec.flatten(-2).max(dim=-1).values[..., None, None]
        log_spec = log_spec - max_val

        if self.top_db is not None:
            log_spec = torch.clamp(log_spec, min=-self.top_db)

        log_spec = torch.nan_to_num(
            log_spec,
            nan=-self.top_db if self.top_db is not None else -80.0,
            posinf=0.0,
            neginf=-self.top_db if self.top_db is not None else -80.0,
        )
        return log_spec

    def normalize_minmax(self, x):
        B, C = x.shape[:2]
        flat = x.view(B, C, -1)
        mins = flat.min(dim=-1).values[..., None, None]
        maxs = flat.max(dim=-1).values[..., None, None]
        x = (x - mins) / (maxs - mins + 1e-7)
        x = torch.nan_to_num(x, nan=0.0, posinf=1.0, neginf=0.0)
        return x

    def normalize_imagenet(self, x):
        return (x - self.imagenet_mean) / self.imagenet_std

    def forward_features(self, x):
        squeeze = False
        if x.dim() == 1:
            x = x.unsqueeze(0)
            squeeze = True

        x = x.float()

        with torch.autocast(device_type="cuda", enabled=False):
            mel = self.mel_transform(x)      # [B, n_mels, time]
            mel_db = self.power_to_db(mel)   # [B, n_mels, time]

            # make image-like tensor: [B, C, H, W]
            mel_img = mel_db.unsqueeze(1).expand(-1, self.channels, -1, -1)
            mel_img = self.resize(mel_img)

            # step 1: normalize to [0, 1]
            mel_norm = self.normalize_minmax(mel_img)

            # step 2: ImageNet normalization
            mel_norm = self.normalize_imagenet(mel_norm)

        if squeeze:
            mel = mel.squeeze(0)
            mel_db = mel_db.squeeze(0)
            mel_img = mel_img.squeeze(0)
            mel_norm = mel_norm.squeeze(0)

        return {
            "mel": mel,
            "mel_db": mel_db,
            "mel_img": mel_img,
            "mel_norm": mel_norm,
        }

    def forward(self, x):
        return self.forward_features(x)["mel_norm"]