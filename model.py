import torch
import torch.nn as nn


def _cnn_block(filters, k):
    f1, f2 = filters
    return nn.Sequential(
        nn.Conv1d(1, f1, kernel_size=k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2),
        nn.Conv1d(f1, f2, kernel_size=k, padding=k // 2), nn.ReLU(), nn.MaxPool1d(2),
    )


def _cnn_out_dim(n_features, filters):
    return filters[1] * ((n_features // 2) // 2)


class CNNLSTM(nn.Module):
    def __init__(self, n_features, n_classes, cfg):
        super().__init__()
        self.cnn = _cnn_block(cfg["CONV_FILTERS"], cfg["KERNEL_SIZE"])
        self.lstm = nn.LSTM(_cnn_out_dim(n_features, cfg["CONV_FILTERS"]),
                            cfg["LSTM_HIDDEN"], num_layers=cfg["LSTM_LAYERS"],
                            batch_first=True)
        self.fc = nn.Linear(cfg["LSTM_HIDDEN"], n_classes)

    def forward(self, x):                                   
        B, L, F = x.shape
        z = self.cnn(x.reshape(B * L, 1, F))                
        z = z.reshape(B, L, -1)
        out, _ = self.lstm(z)                               
        return self.fc(out[:, -1, :])                     


class CNNOnly(nn.Module):
    def __init__(self, n_features, n_classes, cfg):
        super().__init__()
        self.cnn = _cnn_block(cfg["CONV_FILTERS"], cfg["KERNEL_SIZE"])
        self.fc = nn.Linear(cfg["SEQ_LEN"] * _cnn_out_dim(n_features, cfg["CONV_FILTERS"]),
                            n_classes)

    def forward(self, x):
        B, L, F = x.shape
        z = self.cnn(x.reshape(B * L, 1, F)).reshape(B, -1)
        return self.fc(z)


class LSTMOnly(nn.Module):
    def __init__(self, n_features, n_classes, cfg):
        super().__init__()
        self.lstm = nn.LSTM(n_features, cfg["LSTM_HIDDEN"], num_layers=cfg["LSTM_LAYERS"],
                            batch_first=True)
        self.fc = nn.Linear(cfg["LSTM_HIDDEN"], n_classes)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1, :])


MODELS = {"cnn_lstm": CNNLSTM, "cnn": CNNOnly, "lstm": LSTMOnly}


def build_model(name, n_features, n_classes, cfg):
    if n_features < 4 and name != "lstm":
        raise ValueError("CNN branch needs at least 4 input features (two MaxPool(2) layers)")
    return MODELS[name](n_features, n_classes, cfg)


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
