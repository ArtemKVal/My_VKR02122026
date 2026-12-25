"""Архитектура и применение сети с сохранёнными преобразованиями."""
import numpy as np
import torch
from torch import nn


class MatrixFillerRecommenderNN(nn.Module):
    def __init__(self, in_features):
        super().__init__()
        # Два скрытых слоя и один числовой выход. На последнем слое нет ReLU, так как ответ стандартизован.
        self.net = nn.Sequential(
            nn.Linear(in_features, 64), nn.ReLU(), nn.Dropout(0.15),
            nn.Linear(64, 32), nn.ReLU(), nn.Linear(32, 1),
        )

    def forward(self, x):
        # Одна строка входа соответствует одному прогнозу соотношения.
        return self.net(x)


def predict_member(model, artifacts, frame):
    # Для новой строки беру сохранённый scaler конкретной сети и тот же порядок столбцов.
    inputs = artifacts["scaler_x"].transform(frame[artifacts["features"]])
    with torch.inference_mode():
        output = model(torch.as_tensor(inputs, dtype=torch.float32)).numpy().ravel()
    return artifacts["scaler_y"].inverse_transform(output.reshape(-1, 1)).ravel()


def predict_ratio(models, artifacts, frame):
    # Сначала возвращаю каждый прогноз в исходную шкалу, только потом усредняю по сетям.
    return np.mean([
        predict_member(model, member, frame)
        for model, member in zip(models, artifacts["members"], strict=True)
    ], axis=0)
