import torch
import torch.nn as nn


class Model(nn.Module):
    def __init__(self, hidden_list, channels_list, dropout_prob=0.0):
        super().__init__()

        assert channels_list[0] == 1, "channels_list must start with input channels = 1 for MNIST"
        dropout_prob = float(dropout_prob)

        def conv_block(in_channels, out_channels):
            layers = [
                nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=1),
                nn.ReLU(),
                nn.MaxPool2d(2, 2),
            ]
            if dropout_prob > 0:
                layers.append(nn.Dropout2d(p=dropout_prob))
            return nn.Sequential(*layers)

        self.features = nn.Sequential(
            *[
                conv_block(channels_list[i], channels_list[i + 1])
                for i in range(len(channels_list) - 1)
            ]
        )

        with torch.no_grad():
            dummy = torch.zeros(1, 1, 28, 28)
            n_features = self.features(dummy).numel()

        def classifier_block(in_features, out_features):
            layers = [nn.Linear(in_features, out_features), nn.ReLU()]
            if dropout_prob > 0:
                layers.append(nn.Dropout(p=dropout_prob))
            return nn.Sequential(*layers)

        hidden_list = [n_features] + hidden_list

        self.classifier = nn.Sequential(
            *[
                classifier_block(hidden_list[i], hidden_list[i + 1])
                for i in range(len(hidden_list) - 1)
            ],
            nn.Linear(hidden_list[-1], 10),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)
