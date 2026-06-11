import os
import numpy as np
from matplotlib import pyplot
import time
from scipy.stats import stats
from sklearn.preprocessing import MinMaxScaler
import math
import os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"
from DataProcess import data_process
import torch
from tqdm import tqdm
from Model import GdTransformer
# from Model import GdTransformer2 as GdTransformer
from config import cfg
import torch.nn as nn
import torch.utils.data
from SolarDataset import clip_dataset
import sys
import torchvision
import random
from scipy.optimize import brentq
from pinballLoss import MleLoss
from MYutils import *
from torch.nn import HuberLoss

# 保持其他导入不变
from DataProcess import data_process
from SolarDataset import clip_dataset
from pinballLoss import MleLoss
from MYutils import *

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

# 定义LSTM+Attention模型
class Attention(nn.Module):
    def __init__(self, hidden_dim):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1)
        )

    def forward(self, lstm_output):
        # lstm_output shape: (batch, seq_len, hidden_dim)
        attn_energy = self.attn(lstm_output)  # (batch, seq_len, 1)
        attn_weights = torch.softmax(attn_energy.squeeze(-1), dim=1).unsqueeze(-1)  # (batch, seq_len, 1)
        weighted_output = lstm_output * attn_weights  # (batch, seq_len, hidden_dim)
        return weighted_output

class LSTMAttentionModel(nn.Module):
    def __init__(self, input_dim, seq_len, output_dim, activation='relu'):
        super().__init__()
        self.lstm = nn.LSTM(input_size=input_dim, hidden_size=32, num_layers=2, batch_first=True)
        self.attention = Attention(32)
        self.activation = self._get_activation(activation)
        self.seq_len = seq_len
        self.fc = nn.Linear(32, output_dim)

    def _get_activation(self, name):
        activations = {
            'relu': nn.ReLU(),
            'tanh': nn.Tanh(),
            'leaky_relu': nn.LeakyReLU(0.01),
            'selu': nn.SELU(),
            'gelu': nn.GELU(),
            'none': nn.Identity()
        }
        return activations.get(name.lower(), nn.ReLU())

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        # lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)
        # lstm_out = self.activation(lstm_out)
        # attn_out = self.attention(lstm_out)  # (batch, seq_len, hidden_dim)
        # flattened = attn_out.reshape(attn_out.size(0), -1)  # (batch, seq_len*hidden_dim)
        # output = self.fc(flattened)  # (batch, output_dim)
        # return output
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)
        lstm_out = self.activation(lstm_out)
        attn_out = self.attention(lstm_out)  # (batch, seq_len, hidden_dim)
        output = self.fc(attn_out)  # (batch, seq_len, output_dim)
        return output


class train():
    def __init__(self):
        self.config = cfg

    def train_one(self, train_label=True):
        set_seed(43)

        dp = data_process()
        dp.data_norm(cfg["name"])

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)

        # 获取输入输出维度参数（需根据数据集确认）
        # 从clip_dataset可推测input特征维度和序列长度
        input_dim = 5
        seq_len = 48
        output_dim = 1

        model = LSTMAttentionModel(input_dim=input_dim, seq_len=seq_len, output_dim=output_dim, activation='tanh')
        model.to(device)

        load_path = self.config['load_path']
        epo_start = 0
        tag = 0
        if tag:
            model = torch.load("./log/LSTMAttentionModel.pth")
            print("加载模型成功")

        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config['learning_rate'], weight_decay=0.2)
        # MLoss = MleLoss(reduction="mean")
        MLoss = HuberLoss(delta=1.0, reduction="mean")
        epoch = self.config['epoch']

        dataset = clip_dataset("train", self.config, dp)
        dataloader_train = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True, num_workers=0)

        dataset = clip_dataset("test", self.config, dp)
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False, num_workers=0)

        log_path = self.config["log_path"]
        if not os.path.exists(log_path):
            os.mkdir(log_path)
        grade = 1

        if train_label:
            for epo in range(epo_start + 1, epoch):
                model.train()
                loss_all = 0
                bar_train = tqdm(dataloader_train, colour="GREEN", ncols=100, file=sys.stdout)
                for index, (solar, feature) in enumerate(bar_train):
                    label = solar.transpose(1, 2).to(device)
                    key_data = feature.permute(0, 2, 3, 1).to(device)
                    b, t, _, _ = key_data.shape
                    key_data = key_data.reshape((b, t, -1))  # (batch, seq_len, input_dim)

                    optimizer.zero_grad()
                    output = model(key_data)
                    loss = MLoss(output, label)
                    loss.backward()
                    optimizer.step()

                    loss_all += loss.item()
                    bar_train.set_postfix({"epoch": str(epo), "train_loss": round(loss.item(), 4)})
                    bar_train.update(1)

                if epo % 5 == 0:
                    with torch.no_grad():
                        model.eval()
                        bar_test = tqdm(dataloader_test, colour="YELLOW", ncols=100, file=sys.stdout)
                        for index, (solar, feature) in enumerate(bar_test):
                            label = solar.transpose(1, 2).to(device)
                            key_data = feature.permute(0, 2, 3, 1).to(device)
                            b, t, _, _ = key_data.shape
                            key_data = key_data.reshape((b, t, -1))

                            output = model(key_data)
                            loss = MLoss(output, label)
                            bar_test.set_postfix({"loss": round(loss.item(), 4)})
                            bar_test.update(1)

                            if grade > loss.item():
                                grade = loss.item()
                                torch.save(model, log_path + "/LSTMAttentionModel.pth")

        print("最佳损失值：", grade)

    def test(self):

        set_seed(43)
        dp = data_process()
        dp.data_norm(cfg["name"])
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)
        tag = 1
        if tag:
            model = torch.load("./log/LSTMAttentionModel.pth")
            print("加载模型成功")

        dataset = clip_dataset("test", self.config, dp)
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False, num_workers=0)

        from scipy import stats
        downRate = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45])
        upperRate = 1 - downRate

        flagList = []
        SwList = []
        AwList = []

        with torch.no_grad():
            model.eval()
            count = 0
            for index, (solar, feature) in enumerate(dataloader_test):
                label = solar.transpose(1, 2).to(device)
                key_data = feature.permute(0, 2, 3, 1).to(device)
                b, t, _, _ = key_data.shape
                key_data = key_data.reshape((b, t, -1))

                output = model(key_data)

                start = time.time()

                end = time.time()
                print("使用时间1：", (end - start))

                # index_m = torch.Tensor([i * 2 for i in range(output.shape[2] // 2)]).long()
                # index_v = torch.Tensor([i * 2 + 1 for i in range(output.shape[2] // 2)]).long()
                # a = np.array(np.array(output[:, :, index_m].cpu()))
                # b = np.array(np.array(output[:, :, index_v].cpu()))
                # k = stats.norm(loc=a, scale=b)
                #
                # # 提取中位预测值作为点预测
                # pred_median = torch.Tensor(k.ppf(0.5)).to(device)  # shape: (batch, seq_len, feature_dim)

        maes = []
        rmses = []
        r2s = []

        N = label.shape[0]  # 测试集样本数，比如天数

        for i in range(N):
            x= label[i]
            y= output[i]
            length = label.shape[0]

            abs_error = torch.abs(x - y)
            sq_error = abs_error ** 2

            mae = abs_error.sum().item() / length
            rmse = math.sqrt(sq_error.sum().item() / length)

            label_mean = label.mean()
            total_var = ((x - label_mean) ** 2).sum().item()
            residual_var = sq_error.sum().item()
            r2 = 1 - residual_var / total_var if total_var != 0 else float('nan')

            print(f"Day {i + 1}: MAE={mae:.4f}, RMSE={rmse:.4f}, R2={r2:.4f}")

            maes.append(mae)
            rmses.append(rmse)
            r2s.append(r2)

        avg_mae = sum(maes) / len(maes)
        avg_rmse = sum(rmses) / len(rmses)
        avg_r2 = sum(r2s) / len(r2s)

        print(f"\nOverall average: MAE={avg_mae:.4f}, RMSE={avg_rmse:.4f}, R2={avg_r2:.4f}")

        return maes, rmses, r2s, avg_mae, avg_rmse, avg_r2

        # length = label.shape[0]
        #
        # # 计算误差
        # abs_error = torch.abs(label - output)
        # sq_error = abs_error ** 2
        #
        # # MAE
        # mae = abs_error.sum().item() / length
        #
        # # RMSE
        # rmse = math.sqrt(sq_error.sum().item() / length)
        #
        # # R2
        # label_mean = label.mean()
        # total_var = ((label - label_mean) ** 2).sum().item()
        # residual_var = sq_error.sum().item()
        # r2 = 1 - residual_var / total_var if total_var != 0 else float('nan')
        #
        #
        # return mae, rmse, r2



if __name__ == '__main__':
    my_train = train()
    # my_train.train_one(train_label=True)
    my_train.test()