"""Original model architectures from the three coursework versions."""
import torch
from torch import nn

class LSTMModel(nn.Module):
    """Single-layer LSTM followed by a two-layer regression head."""

    def __init__(self, input_size, hidden_size, output_size):
        super(LSTMModel, self).__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x):
        _, (h_n, _) = self.lstm(x)
        h_last = h_n[-1]
        out = self.relu(self.fc1(h_last))
        out = self.fc2(out)
        return out


class GRUModel(nn.Module):
    """Single-layer GRU followed by a two-layer regression head."""

    def __init__(self, input_size, hidden_size, output_size):
        super(GRUModel, self).__init__()
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.fc1 = nn.Linear(hidden_size, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x):
        _, h_n = self.gru(x)
        h_last = h_n[-1]
        out = self.relu(self.fc1(h_last))
        out = self.fc2(out)
        return out


class NARXModel(nn.Module):
    """NARX-inspired flattened-window MLP, not a recurrent NARX network."""

    def __init__(self, input_size, look_back, output_size):
        super(NARXModel, self).__init__()
        in_dim = input_size * look_back
        self.fc1 = nn.Linear(in_dim, 128)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, output_size)

    def forward(self, x):
        b, seq_len, f = x.shape
        x_flat = x.reshape(b, seq_len * f)
        out = self.relu(self.fc1(x_flat))
        out = self.relu(self.fc2(out))
        out = self.fc3(out)
        return out


class TCNBlock(nn.Module):
    """Residual block with two dilated causal convolutions."""

    def __init__(self, in_ch, out_ch, kernel_size, dilation):
        super(TCNBlock, self).__init__()
        padding = (kernel_size - 1) * dilation
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.relu = nn.ReLU()
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation)
        self.downsample = nn.Conv1d(in_ch, out_ch, 1) if in_ch != out_ch else None

    def forward(self, x):
        out = self.conv1(x)
        out = self.relu(out)
        out = self.conv2(out)
        out = out[:, :, :x.size(2)]
        if self.downsample is not None:
            x = self.downsample(x)
        out = self.relu(out + x)
        return out


class TCNModel(nn.Module):
    """Three residual temporal convolution blocks with dilations 1, 2, and 4."""

    def __init__(self, input_size, hidden_size, output_size, kernel_size=3):
        super(TCNModel, self).__init__()
        ch_in = input_size
        ch1 = hidden_size
        ch2 = hidden_size
        self.block1 = TCNBlock(ch_in, ch1, kernel_size, dilation=1)
        self.block2 = TCNBlock(ch1, ch2, kernel_size, dilation=2)
        self.block3 = TCNBlock(ch2, ch2, kernel_size, dilation=4)
        self.fc1 = nn.Linear(ch2, 64)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(64, output_size)

    def forward(self, x):
        x = x.transpose(1, 2)
        out = self.block1(x)
        out = self.block2(out)
        out = self.block3(out)
        out_last = out[:, :, -1]
        out = self.relu(self.fc1(out_last))
        out = self.fc2(out)
        return out
