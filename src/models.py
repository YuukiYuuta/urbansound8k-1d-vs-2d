"""Model architectures for the 1D CNN, 2D CNN and 1D+2D fusion models.

Every model provides:
  * forward(*inputs): returns logits of shape (B, 10).
  * forward_features(*inputs): returns a dict with 'logits' and 'emb' of
    shape (B, 128). The fusion model also returns 'emb_1d', 'emb_2d',
    'aux_1d' and 'aux_2d'.
"""
from __future__ import annotations

import torch
import torch.nn as nn

N_CLASSES = 10


class EmbeddingHead(nn.Module):
    """Linear, BatchNorm1d and ReLU layers that produce an embedding.

    The output is the embedding taken after ReLU and before dropout.
    """

    def __init__(self, in_dim: int, emb_dim: int):
        """Initializes the head.

        Args:
            in_dim: Size of the input features.
            emb_dim: Size of the embedding.
        """
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, emb_dim),
                                 nn.BatchNorm1d(emb_dim), nn.ReLU(inplace=True))

    def forward(self, x):
        """Maps input features to the embedding.

        Args:
            x: Input features of shape (B, in_dim).

        Returns:
            Embedding of shape (B, emb_dim).
        """
        return self.net(x)


def classifier(emb_dim: int, dropout: float) -> nn.Sequential:
    """Builds a dropout layer followed by a linear classifier.

    Args:
        emb_dim: Size of the input embedding.
        dropout: Dropout probability.

    Returns:
        Sequential module that outputs logits for N_CLASSES classes.
    """
    return nn.Sequential(nn.Dropout(dropout), nn.Linear(emb_dim, N_CLASSES))


class Conv1DBackbone(nn.Module):
    """Five-block 1D CNN backbone with global average pooling.

    Each block is Conv1d, BatchNorm1d and ReLU, followed by MaxPool1d except
    in block 5.
    """

    def __init__(self, channels: list[int], first: dict, pool: int):
        """Builds the 1D convolutional backbone.

        Args:
            channels: Number of output channels of each block.
            first: Settings of the first convolution, with keys "kernel",
                "stride" and "padding".
            pool: Kernel size of the max-pooling layers.
        """
        super().__init__()
        layers, c_in = [], 1
        for i, c in enumerate(channels):
            if i == 0:
                conv = nn.Conv1d(c_in,
                                 c,
                                 first["kernel"],
                                 stride=first["stride"],
                                 padding=first["padding"],
                                 bias=False)
            else:
                conv = nn.Conv1d(c_in, c, 3, padding=1, bias=False)
            layers += [conv, nn.BatchNorm1d(c), nn.ReLU(inplace=True)]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool1d(pool))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.out_dim = c_in

    @property
    def first_conv(self) -> nn.Conv1d:
        """Returns the first convolution layer of the backbone."""
        return self.features[0]

    def forward(self, x):
        """Computes pooled features for a batch of waveforms.

        Args:
            x: Input tensor of shape (B, 1, N).

        Returns:
            Feature tensor of shape (B, out_dim).
        """
        return self.pool(self.features(x)).flatten(1)


class Conv2DBackbone(nn.Module):
    """Five-block 2D CNN backbone with global average pooling.

    Each block is Conv2d 3x3, BatchNorm2d and ReLU, followed by MaxPool2d
    except in block 5.
    """

    def __init__(self, in_channels: int, channels: list[int], pool: int):
        """Builds the 2D convolutional backbone.

        Args:
            in_channels: Number of input channels.
            channels: Number of output channels of each block.
            pool: Kernel size of the max-pooling layers.
        """
        super().__init__()
        layers, c_in = [], in_channels
        for i, c in enumerate(channels):
            layers += [
                nn.Conv2d(c_in, c, 3, padding=1, bias=False),
                nn.BatchNorm2d(c),
                nn.ReLU(inplace=True)
            ]
            if i < len(channels) - 1:
                layers.append(nn.MaxPool2d(pool))
            c_in = c
        self.features = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.out_dim = c_in

    @property
    def last_block(self) -> nn.Module:
        """Returns the ReLU of block 5, the Grad-CAM target layer."""
        return self.features[-1]

    def forward(self, x):
        """Computes pooled features for a batch of images.

        Args:
            x: Input tensor of shape (B, C, H, W), with C equal to in_channels.

        Returns:
            Feature tensor of shape (B, out_dim).
        """
        return self.pool(self.features(x)).flatten(1)


class _SingleStream(nn.Module):
    """Backbone, embedding head and classifier for one input stream."""

    def __init__(self, backbone: nn.Module, emb_dim: int, dropout: float):
        super().__init__()
        self.backbone = backbone
        self.head = EmbeddingHead(backbone.out_dim, emb_dim)
        self.classifier = classifier(emb_dim, dropout)

    def forward_features(self, x):
        """Returns the logits and the embedding for a batch.

        Args:
            x: Model input for the backbone.

        Returns:
            Dict with keys 'logits' (B, 10) and 'emb' (B, emb_dim).
        """
        emb = self.head(self.backbone(x))
        return {"logits": self.classifier(emb), "emb": emb}

    def forward(self, x):
        """Returns the logits for a batch.

        Args:
            x: Model input for the backbone.

        Returns:
            Logits of shape (B, 10).
        """
        return self.forward_features(x)["logits"]


class Model1D_CNN(_SingleStream):
    """1D CNN classifier on raw waveforms."""

    def __init__(self, cfg: dict):
        """Builds the model from the experiment config.

        Args:
            cfg: Parsed experiment config.
        """
        m = cfg["model"]
        super().__init__(
            Conv1DBackbone(m["channels"], m["conv1d_first"], m["pool1d"]),
            m["embedding_dim"], m["dropout"])


class Model2D_Mel(_SingleStream):
    """2D CNN classifier on log-Mel spectrograms."""

    def __init__(self, cfg: dict):
        """Builds the model from the experiment config.

        Args:
            cfg: Parsed experiment config.
        """
        m = cfg["model"]
        super().__init__(Conv2DBackbone(1, m["channels"], m["pool2d"]),
                         m["embedding_dim"], m["dropout"])


class Model2D_Matrix(_SingleStream):
    """2D CNN classifier on three-channel GAF/MTF images."""

    def __init__(self, cfg: dict):
        """Builds the model from the experiment config.

        Args:
            cfg: Parsed experiment config.
        """
        m = cfg["model"]
        super().__init__(Conv2DBackbone(3, m["channels"], m["pool2d"]),
                         m["embedding_dim"], m["dropout"])


class Model1D2D_Fusion(nn.Module):
    """Dual-stream model that fuses 1D and 2D embeddings.

    The embeddings [E_1D || E_2D] pass through Linear(256, 128), BatchNorm1d
    and ReLU to give E_fusion. The classifier runs on E_fusion, and auxiliary
    heads run on each stream's embedding.
    """

    def __init__(self, cfg: dict):
        """Builds the fusion model from the experiment config.

        Args:
            cfg: Parsed experiment config.
        """
        super().__init__()
        m = cfg["model"]
        d, p = m["embedding_dim"], m["dropout"]
        self.backbone_1d = Conv1DBackbone(m["channels"], m["conv1d_first"],
                                          m["pool1d"])
        self.backbone_2d = Conv2DBackbone(1, m["channels"], m["pool2d"])
        self.head_1d = EmbeddingHead(self.backbone_1d.out_dim, d)
        self.head_2d = EmbeddingHead(self.backbone_2d.out_dim, d)
        self.fusion = EmbeddingHead(2 * d, d)
        self.classifier = classifier(d, p)
        self.aux_1d = classifier(d, p)
        self.aux_2d = classifier(d, p)

    def forward_features(self, x1d, x2d):
        """Returns the logits, embeddings and auxiliary logits for a batch.

        Args:
            x1d: Waveform input of shape (B, 1, N).
            x2d: Log-Mel input of shape (B, 1, n_mels, frames).

        Returns:
            Dict with keys 'logits', 'emb', 'emb_1d', 'emb_2d', 'aux_1d' and
            'aux_2d'.
        """
        e1 = self.head_1d(self.backbone_1d(x1d))
        e2 = self.head_2d(self.backbone_2d(x2d))
        ef = self.fusion(torch.cat([e1, e2], dim=1))
        return {
            "logits": self.classifier(ef),
            "emb": ef,
            "emb_1d": e1,
            "emb_2d": e2,
            "aux_1d": self.aux_1d(e1),
            "aux_2d": self.aux_2d(e2)
        }

    def forward(self, x1d, x2d):
        """Returns the fused logits for a batch.

        Args:
            x1d: Waveform input of shape (B, 1, N).
            x2d: Log-Mel input of shape (B, 1, n_mels, frames).

        Returns:
            Logits of shape (B, 10).
        """
        return self.forward_features(x1d, x2d)["logits"]


MODELS = {
    "1d": Model1D_CNN,
    "2d": Model2D_Mel,
    "fusion": Model1D2D_Fusion,
    "matrix": Model2D_Matrix
}
MODEL_DISPLAY = {
    "1d": "1D_CNN",
    "2d": "2D_Mel",
    "fusion": "Fusion_1D2D",
    "matrix": "2D_Matrix",
    "late": "LateFusion_1D_2D"
}
INPUT_TYPE = {
    "1d": "Raw waveform",
    "2d": "Log-Mel spectrogram",
    "fusion": "Waveform + Log-Mel",
    "matrix": "GAF/MTF (log-RMS envelope)",
    "late": "Waveform + Log-Mel"
}


def build_model(name: str, cfg: dict) -> nn.Module:
    """Builds a model by name.

    Args:
        name: Model key, one of "1d", "2d", "fusion" or "matrix".
        cfg: Parsed experiment config.

    Returns:
        The constructed model.
    """
    return MODELS[name](cfg)


def dummy_inputs(name: str,
                 cfg: dict,
                 batch: int = 1,
                 device="cpu") -> tuple[torch.Tensor, ...]:
    """Creates zero-valued inputs with the shapes a model expects.

    Args:
        name: Model key, one of "1d", "2d", "fusion" or "matrix".
        cfg: Parsed experiment config.
        batch: Batch size.
        device: Device on which to create the tensors.

    Returns:
        Tuple of input tensors for the model's forward method.
    """
    n = cfg["audio"]["n_samples"]
    frames = 1 + n // cfg["logmel"]["hop_length"]
    mel = (batch, 1, cfg["logmel"]["n_mels"], frames)
    s = cfg["gafmtf"]["paa_size"]
    return {
        "1d": (torch.zeros(batch, 1, n, device=device),),
        "2d": (torch.zeros(*mel, device=device),),
        "fusion": (torch.zeros(batch, 1, n,
                               device=device), torch.zeros(*mel,
                                                           device=device)),
        "matrix": (torch.zeros(batch, 3, s, s, device=device),),
    }[name]
