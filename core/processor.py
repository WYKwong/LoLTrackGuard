import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from joblib import load
import os

class LSTMAutoencoder(nn.Module):
    def __init__(self, sequence_length=10, n_features=9):
        super(LSTMAutoencoder, self).__init__()
        self.sequence_length = sequence_length
        self.encoder_l1 = nn.LSTM(n_features, 128, batch_first=True)
        self.encoder_l2 = nn.LSTM(128, 64, batch_first=True)
        
        self.decoder_l1 = nn.LSTM(64, 64, batch_first=True)
        self.decoder_l2 = nn.LSTM(64, 128, batch_first=True)
        self.dense = nn.Linear(128, n_features)

    def forward(self, x):
        x, _ = self.encoder_l1(x)
        x, _ = self.encoder_l2(x)
        x = x[:, -1, :]
        x = x.unsqueeze(1).repeat(1, self.sequence_length, 1)
        x, _ = self.decoder_l1(x)
        x, _ = self.decoder_l2(x)
        x = self.dense(x)
        return x

class AnomalyProcessor:
    def __init__(self, model_path='model/tracker_lstm.pt', scaler_path='utils/universal_scaler.joblib'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = LSTMAutoencoder(sequence_length=10, n_features=9).to(self.device)
        self.model.load_state_dict(torch.load(model_path, map_location=self.device, weights_only=True))
        self.model.eval()
        self.scaler = load(scaler_path)
        self.sequence_length = 10
        self.n_features = 9

    def calculate_features(self, df):
        if len(df) == 0:
            return df
        data = df.copy()
        data['Time_Delta'] = data['Time'].diff().bfill()
        data['Velocity_X'] = data['X'].diff().fillna(0) / data['Time_Delta'].replace(0, 1e-6)
        data['Velocity_Y'] = data['Y'].diff().fillna(0) / data['Time_Delta'].replace(0, 1e-6)

        data['Acceleration_X'] = data['Velocity_X'].diff().fillna(0) / data['Time_Delta'].replace(0, 1e-6)
        data['Acceleration_Y'] = data['Velocity_Y'].diff().fillna(0) / data['Time_Delta'].replace(0, 1e-6)

        data['Angle'] = np.arctan2(data['Velocity_Y'], data['Velocity_X'])
        data['Angular_Change'] = data['Angle'].diff().bfill()

        data['Distance'] = np.sqrt(data['X'].diff().fillna(0)**2 + data['Y'].diff().fillna(0)**2)
        
        data = data.drop(['Time', 'Angle'], axis=1)
        return data

    def process_data(self, cursor_data):
        # cursor_data is a list of [time, x, y]
        if len(cursor_data) < self.sequence_length:
            return [], []

        df = pd.DataFrame(cursor_data, columns=['Time', 'X', 'Y'])
        features = self.calculate_features(df)
        
        # Replace infs and nans if any
        features = features.replace([np.inf, -np.inf], np.nan).fillna(0)
        
        normalized_features = self.scaler.transform(features)

        # Segment without overlap identically to the original training setup
        rows_to_use = (normalized_features.shape[0] // self.sequence_length) * self.sequence_length
        normalized_features = normalized_features[:rows_to_use]
        
        if rows_to_use == 0:
            return [], []

        sequences = normalized_features.reshape(-1, self.sequence_length, self.n_features)
        
        # We also want to map back the time for each sequence
        # We can take the ending time of each sequence block
        times = df['Time'].values[:rows_to_use]
        sequence_times = times[self.sequence_length-1::self.sequence_length]

        with torch.no_grad():
            tensor_seq = torch.FloatTensor(sequences).to(self.device)
            reconstructed = self.model(tensor_seq)
            mse = torch.mean(torch.pow(tensor_seq - reconstructed, 2), dim=(1, 2)).cpu().numpy()

        return mse.tolist(), sequence_times.tolist()
