"""
LSTM Model for Multi-Modal Stress Detection

Implements an LSTM-based temporal model to capture
physiological stress dynamics from fused HRV and EDA features
extracted from wearable sensors.

Input shape: (B, T, F)
Output: stress prediction (classification or regression)
"""

import torch
import torch.nn as nn
from typing import Optional


class StressLSTM(nn.Module):
    """
    LSTM-based model for stress detection.
    """

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
        bidirectional: bool = True,
        num_classes: Optional[int] = None
    ):
        """
        Args:
            input_dim (int): Number of input features per timestep
            hidden_dim (int): LSTM hidden dimension
            num_layers (int): Number of LSTM layers
            dropout (float): Dropout probability
            bidirectional (bool): Use bidirectional LSTM
            num_classes (int, optional): If provided, performs classification;
                                         otherwise regression
        """
        super().__init__()

        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.lstm = nn.LSTM(
            input_size=input_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            dropout=dropout if num_layers > 1 else 0.0,
            batch_first=True,
            bidirectional=bidirectional
        )

        self.dropout = nn.Dropout(dropout)

        output_dim = hidden_dim * self.num_directions

        if num_classes is not None:
            # Classification head
            self.head = nn.Linear(output_dim, num_classes)
        else:
            # Regression head (continuous stress score)
            self.head = nn.Linear(output_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x (Tensor): Input sequence (B, T, F)

        Returns:
            Tensor: Stress prediction
        """

        # LSTM output: (B, T, H * directions)
        out, _ = self.lstm(x)

        # Use last timestep representation
        last_out = out[:, -1, :]

        last_out = self.dropout(last_out)
        output = self.head(last_out)

        return output
