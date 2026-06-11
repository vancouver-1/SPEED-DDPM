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
from pinballLoss import ALLPinballLoss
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

        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden_dim)
        lstm_out = self.activation(lstm_out)
        attn_out = self.attention(lstm_out)  # (batch, seq_len, hidden_dim)
        output = self.fc(attn_out)  # (batch, seq_len, output_dim)
        return output


class train():
    def __init__(self):
        self.config = cfg

        self.quantiles = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45,
                      0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95]
    def train_one(self, train_label=True):
        set_seed(43)

        dp = data_process()
        dp.data_norm(cfg["name"])

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)

        # 获取输入输出维度参数（需根据数据集确认）
        # 从clip_dataset可推测input特征维度和序列长度
        input_dim = 6
        seq_len = 48

        output_dim = len(self.quantiles)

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
        MLoss = ALLPinballLoss(reduction="mean")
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
            best_epoch = 0  # 记录最佳 epoch
            for epo in range(epo_start + 1, epoch):
                model.train()
                loss_all = 0
                bar_train = tqdm(dataloader_train, colour="GREEN", ncols=100, file=sys.stdout)
                for index, (solar, feature) in enumerate(bar_train):
                    label = solar.transpose(1, 2).to(device)
                    # 因为label是点值，需要扩展到和output维度对应（每个分位数的target相同）
                    label_expand = label.expand(-1, -1, output_dim)
                    key_data = feature.permute(0, 2, 3, 1).to(device)
                    b, t, _, _ = key_data.shape
                    key_data = key_data.reshape((b, t, -1))  # (batch, seq_len, input_dim)

                    optimizer.zero_grad()
                    output = model(key_data)
                    loss = MLoss(output, label_expand)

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
                            label_expand = label.expand(-1, -1, output_dim)

                            key_data = feature.permute(0, 2, 3, 1).to(device)
                            b, t, _, _ = key_data.shape
                            key_data = key_data.reshape((b, t, -1))

                            output = model(key_data)
                            loss = MLoss(output,label_expand)
                            bar_test.set_postfix({"loss": round(loss.item(), 4)})
                            bar_test.update(1)

                            if grade > loss.item():
                                grade = loss.item()
                                best_epoch = str(epo)  # 更新最佳 epoch
                                torch.save(model, log_path + "/LSTMAttentionModel.pth")

        print("最佳损失值：",best_epoch, grade)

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
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False,
                                                      num_workers=0)
        all_aw = []
        with torch.no_grad():
            model.eval()
            num_pairs = len(self.quantiles) // 2

            all_aw_per_interval = {
                f"[{self.quantiles[i]:.2f},{self.quantiles[-(i + 1)]:.2f}]": []
                for i in range(num_pairs)
            }
            all_sw_per_interval = {
                f"[{self.quantiles[i]:.2f},{self.quantiles[-(i + 1)]:.2f}]": []
                for i in range(num_pairs)
            }

            total_picp = [0 for _ in range(num_pairs)]
            total_count_per_interval = [0 for _ in range(num_pairs)]

            for index, (solar, feature) in enumerate(dataloader_test):
                label = solar.transpose(1, 2).to(device)  # (batch, seq_len, 1)
                label = label.squeeze(-1)  # (batch, seq_len)

                key_data = feature.permute(0, 2, 3, 1).to(device)
                b, t, _, _ = key_data.shape
                key_data = key_data.reshape((b, t, -1))

                output = model(key_data)  # (batch, seq_len, num_quantiles)
                median_idx = self.quantiles.index(0.5)
                output_median = output[:, :, median_idx]  # shape: (batch, seq_len)
                lower_bounds = output[:, :, :num_pairs]
                upper_bounds = torch.flip(output[:, :, -num_pairs:], dims=[2])

                for i in range(num_pairs):
                    lower = lower_bounds[:, :, i]
                    upper = upper_bounds[:, :, i]
                    widths = (upper - lower).mean().item()
                    interval_key = f"[{self.quantiles[i]:.2f},{self.quantiles[-(i + 1)]:.2f}]"
                    all_aw_per_interval[interval_key].append(widths)

                    # PICP计算
                    covered = ((label >= lower) & (label <= upper)).float()
                    total_picp[i] += covered.sum().item()
                    total_count_per_interval[i] += covered.numel()

                    # SW计算（Score Width）
                    q_low = self.quantiles[i]
                    q_high = self.quantiles[-(i + 1)]

                    under_penalty_factor = 1.0 / q_low
                    over_penalty_factor = 1.0 / (1.0 - q_high)

                    under_penalty = (lower - label).clamp(min=0) * under_penalty_factor
                    over_penalty = (label - upper).clamp(min=0) * over_penalty_factor

                    penalty = (under_penalty + over_penalty).mean().item()
                    sw = widths + penalty
                    all_sw_per_interval[interval_key].append(sw)

            # 输出各区间结果
            print("\n各置信区间的覆盖概率 (PICP)、平均宽度 (AW) 与 Score Width (SW) 及 PICE：")
            picp_list, aw_avg_list, sw_avg_list, pice_list = [], [], [], []

            for i in range(num_pairs):
                lower_q = self.quantiles[i]
                upper_q = self.quantiles[-(i + 1)]
                interval = f"[{lower_q:.2f}, {upper_q:.2f}]"

                avg_picp = total_picp[i] / total_count_per_interval[i] if total_count_per_interval[i] > 0 else 0

                aw_key = f"[{lower_q:.2f},{upper_q:.2f}]"
                aw_list = all_aw_per_interval.get(aw_key, [])
                avg_aw = sum(aw_list) / len(aw_list) if aw_list else 0

                sw_list = all_sw_per_interval.get(aw_key, [])
                avg_sw = sum(sw_list) / len(sw_list) if sw_list else 0

                # === 新增PICE计算 ===
                nominal_level = upper_q - lower_q  # 名义置信区间
                pice = abs(avg_picp - nominal_level)  # 置信区间覆盖误差

                print(f"区间 {interval} -> PICP: {avg_picp:.4f}, AW: {avg_aw:.4f}, SW: {avg_sw:.4f}, PICE: {pice:.4f}")

                picp_list.append(avg_picp)
                aw_avg_list.append(avg_aw)
                sw_avg_list.append(avg_sw)
                pice_list.append(pice)

            # 整体平均值
            e_picp = sum(picp_list) / len(picp_list) if picp_list else 0
            e_aw = sum(aw_avg_list) / len(aw_avg_list) if aw_avg_list else 0
            e_sw = sum(sw_avg_list) / len(sw_avg_list) if sw_avg_list else 0
            e_pice = sum(pice_list) / len(pice_list) if pice_list else 0

            print(f"\nPICP的均值：{e_picp:.4f}")
            print(f"AW的均值：{e_aw:.4f}")
            print(f"SW的均值：{e_sw * 33:.4f}")
            print(f"PICE的均值：{e_pice:.4f}")

        maes = []
        rmses = []
        r2s = []

        # 获取标签和预测值，并确保维度正确
        label_values = label.cpu().numpy()  # (batch_size, seq_len)
        output_median_values = output_median.cpu().numpy()  # (batch_size, seq_len)

        # 按天分割数据（假设batch_size是天数，seq_len是每天的时间步数）
        num_days = label_values.shape[0]  # 天数
        seq_len = label_values.shape[1]  # 每天的时间步数

        # 遍历每一天，计算当天的MAE、RMSE和R²
        for day in range(num_days):
            day_labels = label_values[day, :]  # 当天所有时间步的真实值 (seq_len,)
            day_predictions = output_median_values[day, :]  # 当天所有时间步的预测值 (seq_len,)

            # 计算当天的MAE
            day_abs_errors = np.abs(day_labels - day_predictions)
            day_mae = np.mean(day_abs_errors)

            # 计算当天的RMSE
            day_sq_errors = day_abs_errors ** 2
            day_rmse = np.sqrt(np.mean(day_sq_errors))

            # 计算当天的R²
            day_mean = np.mean(day_labels)
            day_tss = np.sum((day_labels - day_mean) ** 2)  # 当天的总平方和
            day_rss = np.sum((day_labels - day_predictions) ** 2)  # 当天的残差平方和
            day_r2 = 1 - (day_rss / day_tss) if day_tss != 0 else float('nan')

            # 存储当天的指标
            maes.append(day_mae)
            rmses.append(day_rmse)
            r2s.append(day_r2)

            # 打印当天的指标
            print(f"Day {day + 1}: MAE={day_mae:.4f}, RMSE={day_rmse:.4f}, R2={day_r2:.4f}")

        # 计算所有天的平均指标
        avg_mae = np.mean(maes)
        avg_rmse = np.mean(rmses)
        avg_r2 = np.mean(r2s)

        print(f"\nOverall average: MAE={avg_mae:.4f}, RMSE={avg_rmse:.4f}, R2={avg_r2:.4f}")

        return maes, rmses, r2s, avg_mae, avg_rmse, avg_r2




if __name__ == '__main__':
    my_train = train()
    # my_train.train_one(train_label=True)
    my_train.test()