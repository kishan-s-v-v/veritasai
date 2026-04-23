"""Phase 2 – Stream 4: Temporal Encoder (TCN)."""
import torch, torch.nn as nn, torch.nn.functional as F
import numpy as np
from typing import List, Optional, Tuple
from dataclasses import dataclass
from loguru import logger
from src.ingestion.rvnn_tree_loader import PropagationTree


@dataclass
class TemporalSignal:
    velocity: np.ndarray; acceleration: np.ndarray
    cumulative: np.ndarray; burstiness: np.ndarray

    @property
    def as_array(self) -> np.ndarray:
        return np.stack([self.velocity, self.acceleration, self.cumulative, self.burstiness], axis=0).astype(np.float32)

    @property
    def scalar_features(self) -> np.ndarray:
        vel = self.velocity
        return np.array([
            vel.max(), self.acceleration.max() - self.acceleration.min(), vel.std(),
            float(np.argmax(vel)) / 30.0,
            float(-np.sum(vel[vel > 0] * np.log(vel[vel > 0] + 1e-8))),
            float((vel > vel.mean()).sum()) / 30.0,
        ], dtype=np.float32)


def extract_temporal_signal(tree: PropagationTree, num_bins=30, window_seconds=1800) -> TemporalSignal:
    bin_size = window_seconds / num_bins
    velocity = np.zeros(num_bins, dtype=np.float32)
    if tree.nodes:
        for node in tree.nodes:
            velocity[min(int(node.time_offset / bin_size), num_bins - 1)] += 1.0
    max_vel = velocity.max()
    if max_vel > 0: velocity = velocity / max_vel
    acceleration = np.diff(velocity, prepend=0.0)
    cumulative = np.cumsum(velocity)
    if cumulative[-1] > 0: cumulative = cumulative / cumulative[-1]
    burstiness = np.zeros(num_bins, dtype=np.float32)
    for i in range(num_bins):
        burstiness[i] = velocity[max(0, i-2):i+3].std()
    if burstiness.max() > 0: burstiness = burstiness / burstiness.max()
    return TemporalSignal(velocity=velocity, acceleration=acceleration,
                          cumulative=cumulative, burstiness=burstiness)


class DilatedConvBlock(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, dilation, dropout=0.2):
        super().__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, padding=padding, dilation=dilation)
        self.norm1 = nn.LayerNorm(out_channels); self.norm2 = nn.LayerNorm(out_channels)
        self.dropout = nn.Dropout(dropout); self.relu = nn.ReLU()
        self.residual_conv = nn.Conv1d(in_channels, out_channels, 1) if in_channels != out_channels else nn.Identity()

    def _chomp(self, x, padding): return x[:, :, :-padding].contiguous() if padding > 0 else x

    def forward(self, x):
        padding = (self.conv1.kernel_size[0] - 1) * self.conv1.dilation[0]
        residual = self.residual_conv(x)
        out = self._chomp(self.conv1(x), padding)
        out = self.relu(self.dropout(self.norm1(out.transpose(1, 2)).transpose(1, 2)))
        out = self._chomp(self.conv2(out), padding)
        out = self.relu(self.dropout(self.norm2(out.transpose(1, 2)).transpose(1, 2)))
        return self.relu(out + residual)


class TemporalEncoder(nn.Module):
    def __init__(self, input_channels=4, num_channels=None, kernel_size=3, output_dim=256, dropout=0.2, num_bins=30):
        super().__init__()
        if num_channels is None: num_channels = [64, 128, 256]
        self.output_dim = output_dim; self.scalar_dim = 6
        channels = [input_channels] + num_channels
        self.tcn_blocks = nn.ModuleList([
            DilatedConvBlock(channels[i], channels[i+1], kernel_size, 2**i, dropout)
            for i in range(len(num_channels))
        ])
        self.projection = nn.Sequential(
            nn.Linear(num_channels[-1] + self.scalar_dim, output_dim), nn.ReLU(), nn.Dropout(dropout)
        )
        logger.info(f"TemporalEncoder: {sum(p.numel() for p in self.parameters() if p.requires_grad):,} params")

    def forward(self, temporal_arrays: torch.Tensor, scalar_features: torch.Tensor) -> torch.Tensor:
        x = temporal_arrays
        for block in self.tcn_blocks: x = block(x)
        return F.normalize(self.projection(torch.cat([x.max(dim=-1).values, scalar_features], dim=-1)), p=2, dim=-1)

    @staticmethod
    def collate_temporal_signals(signals) -> Tuple[torch.Tensor, torch.Tensor]:
        return (torch.tensor(np.stack([s.as_array for s in signals]), dtype=torch.float32),
                torch.tensor(np.stack([s.scalar_features for s in signals]), dtype=torch.float32))
