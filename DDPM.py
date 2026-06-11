"""
DDPM    Script Version Apr 17th 2023
"""
import os
import time
from MYutils import *
from tqdm import tqdm
import torch
from torch.cuda import amp
from torchmetrics import MeanMetric
from IPython.display import display
from tools import get
import numpy as np
import random
import math
from matplotlib import pyplot
import matplotlib as mpl
from LSTM import LSTMAttentionModel
from LSTM import Attention
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt



class Diffusion_setting:
    def __init__(self, num_diffusion_timesteps=1000, img_shape=(3, 64, 64), device="cpu",speed_k=5, speed_r=2, lambda_=0.6):
        self.num_diffusion_timesteps = num_diffusion_timesteps
        self.img_shape = img_shape
        self.device = device

        self.initialize()


        # 新增SpeeD参数
        self.speed_k = speed_k  # 抑制强度
        self.speed_r = speed_r  # 方差缩减阈值
        self.lambda_ = lambda_  # 权重对称天花板
        self.speed_probs = None  # 非对称采样概率
        self.change_aware_weights = None  # 变化感知权重

        # 初始化时计算
        self._init_speed_components()

    def _init_speed_components(self):
            # 计算收敛区阈值τ
            beta0 = 0.0001
            delta_beta = 0.02
            self.tau = int(np.sqrt(2 * self.num_diffusion_timesteps * np.log(self.speed_r) / delta_beta)
                           - self.num_diffusion_timesteps * beta0 / delta_beta)

            # 生成非对称采样概率
            self.speed_probs = torch.ones(self.num_diffusion_timesteps, device=self.device)
            self.speed_probs[self.tau:] *= 1 / self.speed_k
            self.speed_probs /= self.speed_probs.sum()

            # 计算变化感知权重
            grad_psi = torch.abs(torch.diff(self.sqrt_one_minus_alpha_cumulative))  # 计算增量梯度
            self.change_aware_weights = (grad_psi - grad_psi.min()) / (grad_psi.max() - grad_psi.min())
            self.change_aware_weights = (1 - self.lambda_) + 2 * self.lambda_ * self.change_aware_weights
            self.change_aware_weights = torch.nn.functional.pad(self.change_aware_weights, (0, 1), value=0)
            # 初始化 _speed_weights 属性
            self._speed_weights = self.change_aware_weights  # 这里可以使用 change_aware_weights 作为 SpeeD 的加权




    def get_loss_weights(self, timesteps):
        return self._speed_weights[timesteps]  # SpeeD加权
    def sample_timesteps(self, batch_size):
        indices = torch.multinomial(self.speed_probs, batch_size, replacement=True)
        return indices.to(self.device)

    def initialize(self):
        # calculate all the settings for every timesteps, store in a tensor matrix
        # BETAs & ALPHAs required at different places in the Algorithm.
        self.betas = self.get_betas()  # a set of all beta(i)s
        self.alphas = 1 - self.betas  # a set of all alpha(i)s
        self.one_by_sqrt_alpha_s = 1. / torch.sqrt(self.alphas)
        self.sqrt_beta_s = torch.sqrt(self.betas)  # the var for denoising

        # a single calculated cumulative values
        self.alpha_cumulative = torch.cumprod(self.alphas, dim=0)
        self.sqrt_alpha_cumulative = torch.sqrt(self.alpha_cumulative)
        self.sqrt_one_minus_alpha_cumulative = torch.sqrt(1 - self.alpha_cumulative)

    def get_betas(self):
        # linear schedule, following original ddpm paper
        scale = 1000 / self.num_diffusion_timesteps  # scale to 1 (under 1000 timesteps)
        beta_start = scale * 1e-4
        beta_end = scale * 0.02
        return torch.linspace(beta_start, beta_end, self.num_diffusion_timesteps,
                              dtype=torch.float32, device=self.device)


def forward_diffusion(DS: Diffusion_setting, X_0: torch.Tensor, timestep: torch.Tensor):
    """
    Diffuse X(0) directly to the X(t) of the timestep t

    Mathematically we proved the X(t) can be calculated based on Betas (Alphas) and X(0) and a ep ~ N(0,1)

    :param DS: Diffusion_settings
    :param X_0: input image batch
    :param timestep: a batch of timesteps required to be diffused [B]

    :return: Diffused X(t)
    """
    # sample a batch of Noise ~ N(0,1)
    eps = torch.randn_like(X_0)  # [B,C,H,W]
    # Images scaled to X_t_batch/sqrt(alpha_t)
    mean = get(DS.sqrt_alpha_cumulative, idxs=timestep) * X_0  # [B,1,1,1] * [B,C,H,W] = [B,C,H,W]

    # Noises scaled to X_t_batch/[1-sqrt(alpha_all)]
    std_dev = get(DS.sqrt_one_minus_alpha_cumulative, idxs=timestep)  # [B,1,1,1]
    # X_t_batch of scaled inputs + scaled noise
    sample = mean + std_dev * eps  # [B,C,H,W] + [B,1,1,1] * [B,C,H,W] = [B,C,H,W]

    return sample, eps  # return ... , gt noise --> model predicts this)


def train_one_epoch2(model, DS, dataloader, optimizer, loss_fn, epoch, total_epochs, timesteps, device):
    # use MeanMetric to log loss
    loss_record = MeanMetric()
    model.train()

    length = 5000

    with tqdm(total=length, dynamic_ncols=True) as tq:
        solar, feature = next(iter(dataloader))
        label = solar.transpose(1, 2).to(device)
        key_data = feature.permute(0, 2, 3, 1).to(device)
        b, t, _, nf = key_data.shape
        key_data = key_data.reshape((b, t, -1))
        shuffle = [i for i in range(solar.shape[0])]
        shuffle = np.array(shuffle)

        shuffle_nf = [i for i in range(nf)]
        shuffle_nf = np.array(shuffle_nf)

        for i in range(length):
            tq.update(1)

            np.random.shuffle(shuffle)
            np.random.shuffle(shuffle_nf)

            # 打乱batch_size维度
            label = label[shuffle,...]
            key_data = key_data[shuffle, ...]

            # 打乱nf维度
            # label = label[...,shuffle_nf]
            # key_data = key_data.reshape((b,t,-1,nf))
            # key_data = key_data[...,shuffle_nf]
            # key_data = key_data.reshape((b, t, -1))

            # Assign a batch of timesteps to each X0 sample
            batch_timesteps = DS.sample_timesteps(label.shape[0]).to(device)
            # batch_timesteps = torch.randint(low=1, high=timesteps, size=(label.shape[0],), device=device)


            # Diffuse the batch of X0 to their required step of t
            X_t_batch, Real_noise_batch = forward_diffusion(DS, label, batch_timesteps)

            # with amp.autocast():

            Pred_noise1 = model(X_t_batch, batch_timesteps, key_data)
            Pred_noise2 = model(X_t_batch, batch_timesteps)
            base_loss1 = loss_fn(Real_noise_batch, Pred_noise1)
            base_loss2 = loss_fn(Real_noise_batch, Pred_noise2)

            weights = DS.get_loss_weights(batch_timesteps).view(-1, 1, 1, 1)  # 维度对齐
            loss1 = (base_loss1 * weights).mean()
            loss2 = (base_loss2 * weights).mean()
            loss = 0.8*loss1 + 0.2*loss2
            # ratio = random.random() #利用这两个训练出来的512效果不好，后面试试上面固定的loss吧
            # loss = ratio*loss1 + (1-ratio)*loss2


            optimizer.zero_grad()


            loss.backward()
            optimizer.step()

            # log the noise predication loss
            loss_value = loss.detach().item()
            loss_record.update(loss_value)
            # tqdm print loss val
            t_mean = batch_timesteps.float().mean().item()
            tq.set_postfix_str(s=(
                f"Loss: {loss_value:.4f} | "
                f"t_mean: {t_mean:.1f}/{timesteps} | "  # 显示平均时间步
                f"loss1: {loss1.item():.4f} | "
                f"loss2: {loss2.item():.4f}"
            ))

        # MeanMetric calculate loss mean
        mean_loss = loss_record.compute().item()
        # tqdm print mean_loss val
        tq.set_postfix_str(s=f"Epoch Loss: {mean_loss:.4f}," )

    return mean_loss
from torchmetrics import MeanMetric

def validate_one_epoch2(model, DS, dataloader, loss_fn, epoch, total_epochs, timesteps, device):

    loss_record = MeanMetric()
    model.eval()

    with torch.no_grad():
        with tqdm(dataloader, dynamic_ncols=True, desc=f"[Val Epoch {epoch}/{total_epochs}]") as tq:
            for solar, feature in tq:
                label = solar.transpose(1, 2).to(device)
                key_data = feature.permute(0, 2, 3, 1).to(device)
                b, t, _, nf = key_data.shape
                key_data = key_data.reshape((b, t, -1))

                # 为每个样本采样一个 timestep t
                batch_timesteps = DS.sample_timesteps(label.shape[0]).to(device)

                # 扩散至 t 时刻，获得 xt 与真实噪声
                X_t_batch, Real_noise_batch = forward_diffusion(DS, label, batch_timesteps)

                # 两种条件/非条件预测
                Pred_noise1 = model(X_t_batch, batch_timesteps, key_data)
                Pred_noise2 = model(X_t_batch, batch_timesteps)

                base_loss1 = loss_fn(Real_noise_batch, Pred_noise1)
                base_loss2 = loss_fn(Real_noise_batch, Pred_noise2)

                weights = DS.get_loss_weights(batch_timesteps).view(-1, 1, 1, 1)
                loss1 = (base_loss1 * weights).mean()
                loss2 = (base_loss2 * weights).mean()
                loss = 0.8 * loss1 + 0.2 * loss2

                loss_value = loss.item()
                loss_record.update(loss_value)

                tq.set_postfix_str(
                    f"Loss: {loss_value:.4f} | "
                    f"t_mean: {batch_timesteps.float().mean().item():.1f}/{timesteps} | "
                    f"loss1: {loss1.item():.4f} | "
                    f"loss2: {loss2.item():.4f}"
                )

        mean_val_loss = loss_record.compute().item()
        print(f"[Val] Epoch {epoch}/{total_epochs} - Mean Loss: {mean_val_loss:.4f}")
        return mean_val_loss


def Denoising_onestep(model, DS: Diffusion_setting, X_t: torch.Tensor, timestep: torch.Tensor, start_at_T=False):
    """
    Denoise X(t) to the X(t-1) using estimated noise at the timestep t

    Mathematically we proved the X(t) can be calculated based on Betas (Alphas) and X(0) and a ep ~ N(0,1)
    :param model:
    :param DS: Diffusion_settings
    :param X_t: input diffused-image batch : [B,C,H,W]
    :param timestep: a batch of timesteps required to be denoised: [B]
    :param start_at_T: the perturbation at step 0 (T) should be 0

    :return: X_t-1
    """
    # sample a batch of Noise ~ N(0,1)
    eps = torch.randn_like(X_t) if not start_at_T else torch.zeros_like(X_t)
    # based on XT to guess what are 'added noise' (denoise)
    predicted_noise = model(X_t, timestep)

    beta_t = get(DS.betas, timestep)  # [B] a batch of beta_t
    one_by_sqrt_alpha_t = get(DS.one_by_sqrt_alpha_s, timestep)  # [B] a batch of 1/sqrt(alpha_t)
    sqrt_one_minus_alpha_cumulative_t = get(DS.sqrt_one_minus_alpha_cumulative,
                                            timestep)  # [B] a batch of sqrt(1-alpha_all)

    mean = one_by_sqrt_alpha_t * (X_t - (beta_t / sqrt_one_minus_alpha_cumulative_t) * predicted_noise)
    var = get(DS.sqrt_beta_s, timestep)  # todo here, the authors take the sqrt(beta_t) from diffusing process
    # instead of mathematical results of [1-alpha_cumulative(t-1)] * beta_t / [1-alpha_cumulative(t)]

    X_t_minus_1 = mean + var * eps

    return X_t_minus_1


def Denoising_onestep2(model, DS: Diffusion_setting, X_t: torch.Tensor, timestep: torch.Tensor, key_data,start_at_T=False):
    # sample a batch of Noise ~ N(0,1)
    eps = torch.randn_like(X_t) if not start_at_T else torch.zeros_like(X_t)
    # based on XT to guess what are 'added noise' (denoise)
    with torch.no_grad():
        predicted_noise_cond = model(X_t, timestep, key_data)
        predicted_noise_ucond = model(X_t, timestep)

    # 就确定为2吧，不要再尝试调这个参数了。
    beta = 0.3
    predicted_noise = predicted_noise_ucond + beta * (predicted_noise_cond - predicted_noise_ucond)
    # predicted_noise = beta * predicted_noise_cond + (1-beta) * predicted_noise_ucond

    # 下面是画图需要的
    # f1 = predicted_noise_cond[0, :, 0].cpu()
    # f2 = predicted_noise_ucond[0, :, 0].cpu()
    # f3 = predicted_noise[0, :, 0].cpu()
    # pyplot.figure(figsize=(10, 6))
    # pyplot.plot(f1, label="Cond",c="ORANGE")
    # # pyplot.xlabel("时间（15min）", fontsize=16)
    # # pyplot.ylabel("噪声", fontsize=16)
    # pyplot.legend(fontsize=16)
    # pyplot.savefig("噪声-条件.svg", format="svg")
    # pyplot.close()
    #
    # pyplot.figure(figsize=(10, 6))
    # pyplot.plot(f2, label="UCond",c="BLUE")
    # pyplot.legend(fontsize=16)
    # pyplot.savefig("噪声-无.svg", format="svg")
    # pyplot.close()
    #
    #
    # pyplot.figure(figsize=(10, 6))
    # pyplot.plot(f3, label="Cond-2", c="RED")
    # pyplot.legend(fontsize=16)
    # pyplot.savefig("噪声-条件加强.svg", format="svg")
    # pyplot.close()
    # exit(0)


    # predicted_noise = predicted_noise_cond
    # predicted_noise = (predicted_noise_cond + predicted_noise_ucond)/0.5

    beta_t = get(DS.betas, timestep)  # [B] a batch of beta_t
    one_by_sqrt_alpha_t = get(DS.one_by_sqrt_alpha_s, timestep)  # [B] a batch of 1/sqrt(alpha_t)
    sqrt_one_minus_alpha_cumulative_t = get(DS.sqrt_one_minus_alpha_cumulative,
                                            timestep)  # [B] a batch of sqrt(1-alpha_all)

    mean = one_by_sqrt_alpha_t * (X_t - (beta_t / sqrt_one_minus_alpha_cumulative_t) * predicted_noise)
    var = get(DS.sqrt_beta_s, timestep)  # todo here, the authors take the sqrt(beta_t) from diffusing process
    # instead of mathematical results of [1-alpha_cumulative(t-1)] * beta_t / [1-alpha_cumulative(t)]

    X_t_minus_1 = mean + var * eps

    return X_t_minus_1

def Denoising_ddim(model, DS: Diffusion_setting, X_t: torch.Tensor, timestep: torch.Tensor, key_data,start_at_T=False,t_prev=None,eta=0.0):
    # sample a batch of Noise ~ N(0,1)
    eps = torch.randn_like(X_t) if not start_at_T else torch.zeros_like(X_t)
    # based on XT to guess what are 'added noise' (denoise)
    with torch.no_grad():
        predicted_noise_cond = model(X_t, timestep, key_data)
        predicted_noise_ucond = model(X_t, timestep)


    beta = 0.3
    predicted_noise = predicted_noise_ucond + beta * (predicted_noise_cond - predicted_noise_ucond)


    alpha_cumulative_prev = get(DS.alpha_cumulative, t_prev)  # [B] a batch of (alpha_prev_all)
    sqrt_one_minus_alpha_cumulative_t = get(DS.sqrt_one_minus_alpha_cumulative,
                                            timestep)  # [B] a batch of sqrt(1-alpha_all)
    sqrt_alpha_cumulative_t = get(DS.sqrt_alpha_cumulative,
                                            timestep)  # [B] a batch of sqrt(alpha_all)
    # DDIM公式从左到右的三部分
    term1 = torch.sqrt(alpha_cumulative_prev) * (X_t-sqrt_one_minus_alpha_cumulative_t*predicted_noise)/sqrt_alpha_cumulative_t
    term2 = torch.sqrt(1-alpha_cumulative_prev-eta**2) * predicted_noise
    term3 = eta * eps

    X_prev = term1 + term2 + term3

    return X_prev


def moving_average(interval, windowsize):
    window = np.ones(int(windowsize)) / float(windowsize)
    re = np.convolve(interval, window, 'same')
    return re


from scipy.optimize import brentq
def find_coverage_range(target_coverage, kde,lower_bound, upper_bound):
    # 定义一个函数，该函数返回一个区间，使得该区间的积分值等于目标覆盖率
    def objective_function(x):
        return kde.integrate_box_1d(-np.inf, x) - target_coverage
    result = brentq(objective_function, lower_bound, upper_bound)
    return result


def calculate_exceed_capacity(upper=None, down=None, truth=None, MEAN=None, exceed_cap=24/76.39):

    # 40--0.5236,50--0.6545,--25--0.3272，35--0.4581，24--0.3141，16--0.2094，20--0.2618，28--0.3665
    power_limit = [0.6545] * 16 + [0.5236] * 16 + [0.6545] * 16  # 长度为48
    daily_exceed_capacity = 0.0

    def add_exceed(val, limit, cap):
        exceed = val - limit
        if exceed > 0:
            if cap is not None and exceed > cap:
                return cap
            else:
                return exceed
        else:
            return 0.0

    if upper is not None:
        for i in range(len(upper)):
            daily_exceed_capacity += add_exceed(upper[i], power_limit[i], exceed_cap)
    if down is not None:
        for i in range(len(down)):
            daily_exceed_capacity += add_exceed(down[i], power_limit[i], exceed_cap)
    if truth is not None:
        for i in range(len(truth)):
            daily_exceed_capacity += add_exceed(truth[i], power_limit[i], exceed_cap)
    if MEAN is not None:
        for i in range(len(MEAN)):
            daily_exceed_capacity += add_exceed(MEAN[i], power_limit[i], exceed_cap)

    return daily_exceed_capacity


# ==============================================================================
# CAN: 新增 K-Medoids 聚类与绘图工具 (不依赖 sklearn-extra，开箱即用)
# ==============================================================================
from sklearn.metrics import pairwise_distances
import numpy as np
import matplotlib.pyplot as plt


class SimpleKMedoids:
    """
    简易 K-Medoids 实现，确保无需安装 sklearn-extra 也能运行。
    使用 PAM (Partitioning Around Medoids) 的简化逻辑。
    """

    def __init__(self, n_clusters=4, max_iter=100, tol=1e-4):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.tol = tol
        self.medoid_indices_ = None
        self.labels_ = None
        self.cluster_centers_ = None

    def fit(self, X):
        # 1. 初始化：随机选择 k 个点作为中心
        m = X.shape[0]
        self.medoid_indices_ = np.random.choice(m, self.n_clusters, replace=False)

        for _ in range(self.max_iter):
            old_medoids = np.copy(self.medoid_indices_)

            # 2. 分配：计算所有点到当前 medoids 的距离，分配簇
            # 使用欧氏距离
            D = pairwise_distances(X, X[self.medoid_indices_], metric='euclidean')
            self.labels_ = np.argmin(D, axis=1)

            # 3. 更新：在每个簇内找到新的 medoid (簇内距离和最小的点)
            for k in range(self.n_clusters):
                cluster_members_idx = np.where(self.labels_ == k)[0]
                if len(cluster_members_idx) == 0:
                    continue

                # 计算簇内成员之间的距离矩阵
                cluster_X = X[cluster_members_idx]
                D_k = pairwise_distances(cluster_X, cluster_X, metric='euclidean')
                cost = np.sum(D_k, axis=1)

                # 找到 cost 最小的成员在原数据中的索引
                best_member_local_idx = np.argmin(cost)
                self.medoid_indices_[k] = cluster_members_idx[best_member_local_idx]

            # 检查收敛
            if np.all(old_medoids == self.medoid_indices_):
                break

        self.cluster_centers_ = X[self.medoid_indices_]
        return self


def extract_and_save_scenarios(generated_samples, truth_sample, index, save_dir="./data"):
    """
    执行 K-Medoids 聚类并保存结果，不干扰主流程
    """
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)

    # 1. 运行 K-Medoids (4个典型场景)
    n_clusters = 4
    kmedoids = SimpleKMedoids(n_clusters=n_clusters)
    kmedoids.fit(generated_samples)

    centers = kmedoids.cluster_centers_
    labels = kmedoids.labels_

    # 2. 计算权重
    weights = []
    for k in range(n_clusters):
        weights.append(np.sum(labels == k) / len(labels))

    # 3. 绘图
    plt.figure(figsize=(10, 6))
    # 绘制所有生成的样本作为背景（灰色，透明）
    for i in range(len(generated_samples)):
        plt.plot(generated_samples[i], color='gray', alpha=0.05, linewidth=0.5)

    # 绘制真实值
    plt.plot(truth_sample, 'k--', linewidth=2.5, label='Ground Truth')

    # 绘制典型场景
    colors = ['#FF0000', '#00FF00', '#0000FF', '#FFA500']  # 红绿蓝橙
    for i in range(n_clusters):
        plt.plot(centers[i], color=colors[i], linewidth=2.5,
                 label=f'Scenario {i + 1} (Prob: {weights[i]:.1%})')

    plt.title(f"Typical Scenarios (K-Medoids) - Sample {index}")
    plt.legend(loc='best')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()

    img_path = os.path.join(save_dir, f'Scenarios_KMedoids_{index}.png')
    plt.savefig(img_path, dpi=300)
    plt.close()

    # 4. 保存数据到 CSV (每一列是一个典型场景)
    # 格式：第一列是真实值，后面4列是典型场景1-4
    csv_data = np.column_stack([truth_sample] + [centers[i] for i in range(n_clusters)])
    header = "GroundTruth," + ",".join([f"Scenario_{i + 1}_w_{weights[i]:.2f}" for i in range(n_clusters)])
    csv_path = os.path.join(save_dir, f'Scenarios_Data_{index}.csv')
    np.savetxt(csv_path, csv_data, delimiter=',', header=header, comments='')

    print(f"  [K-Medoids] 典型场景已提取: {img_path}")


# ==============================================================================

from torch.utils.data import Subset
@torch.inference_mode()
def reverse_diffusion2(model, DS, dataset, timesteps=1000, device="cpu",mv=None ,idx_slice=None, title_hint=""):
    model.eval()
    if idx_slice is None:
        idx_slice = list(range(len(dataset)))
    else:
        idx_slice = list(idx_slice)  # 确保可下标访问

    subset = Subset(dataset, idx_slice)

    # dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,num_workers=0)
    dataloader = torch.utils.data.DataLoader(subset, batch_size=1, shuffle=False, num_workers=0)
    print(f"\n==== 开始处理 {title_hint}（样本数：{len(idx_slice)}）====")

    noise_num = 200
    flagList = []
    SwList = []
    AwList = []
    PICEList = []
    mape = []
    rmse = []
    r2 = []
    idList = []
    MPICD90List = []
    MPICD80List = []
    MPICDList = []
    daily_capacity_90upper_list = []
    daily_capacity_90down_list = []
    daily_capacity_80upper_list = []
    daily_capacity_80down_list = []
    daily_capacity_70upper_list = []
    daily_capacity_70down_list = []
    daily_capacity_60upper_list = []
    daily_capacity_60down_list = []
    daily_capacity_50upper_list = []
    daily_capacity_50down_list = []
    daily_capacity_truth_list = []
    daily_capacity_MEAN_list = []
    count = 0
    add_norm = True
    # outputList = [13,33,63,112]
    csvList = [7,19,20,24,34,51,52]
    csvList = [13]


    from Model import GdTransformer
    #
    gd = GdTransformer()
    gd.to(device)
    # lstm = LSTMAttentionModel()
    # lstm.to(device)

    tag = 1
    if tag:
        gd = torch.load("./log/GdTransformer2.pth")
        print("加载Gd模型成功")
        # LSTM = torch.load("./log/LSTMAttentionModel.pth")
        # print("加载LSTM模型成功")


    from scipy import stats
    for local_i, (solar, feature) in enumerate(dataloader):
        index = idx_slice[local_i]  # 映射到原始 dataset 的全局索引
        # if index not in csvList:
        #     continue
        # if index<39:
        #     continue

        # label = solar.unsqueeze(2).to(device)
        # key_data = feature.to(device).repeat(noise_num,1,1)
        label = solar.transpose(1, 2).to(device)
        key_data = feature.permute(0, 2, 3, 1).to(device)
        b, t, _, _ = key_data.shape
        key_data = key_data.reshape((b, t, -1)).repeat(noise_num,1,1)


        gd_data = feature.permute(0, 2, 3, 1).to(device)
        gd_data = gd_data.reshape((b, t, -1))
        output_gd = gd(gd_data)
        output_gd[output_gd < 0] = 0.0
        index_m = torch.Tensor([i * 2 for i in range(output_gd.shape[2] // 2)]).long()
        index_v = torch.Tensor([i * 2 + 1 for i in range(output_gd.shape[2] // 2)]).long()
        gd_std = output_gd[:, :, index_v]
        gd_mean = output_gd[:, :, index_m]
        # gd_mean = output_gd
        # X_t_batch = gd_mean.repeat(noise_num, 1, 1)
        X_t_batch = torch.normal(gd_mean.repeat(noise_num, 1, 1), gd_std.repeat(noise_num, 1, 1))

        # Diffuse the batch of X0 to their required step of t
        # 生成[0,1)间的随机数，符合实际数据加噪声后的情况。有了这种方法后，可以用很多的噪声来产生特定条件下的负荷数据了
        # X_t_batch = torch.randn((noise_num, label.shape[1] , label.shape[2]), device=device)
        # batch_timesteps = torch.randint(low=timesteps, high=timesteps, size=(noise_num,), device=device)

        # 基于训练集的均值和方差
        # X_t_batch = []
        # for i in range(len(mv)):
        #     # temp = torch.normal(mv[i][0],1,size=(noise_num, label.shape[1], 1)).to(device)
        #     temp = torch.normal(label[0,:,i].cpu().mean(), label[0,:,i].cpu().std(), size=(noise_num, label.shape[1], 1)).to(device)
        #     X_t_batch.append(temp)
        # X_t_batch = torch.cat(X_t_batch,dim=-1)
        # batch_timesteps = (torch.ones(size=(noise_num,), device=device) * timesteps - 1).to(torch.int64)
        # X_t_batch,_ = forward_diffusion(DS, X_t_batch, batch_timesteps)




        # DDIM去噪
        step = 10
        if timesteps%step!=0:
            print("timestep必须能整除以step")
            exit(0)
        ddim_timestep = [i for i in range(timesteps-1,-1,-step)]
        for i in range(len(ddim_timestep)-1):
            prev = torch.ones(X_t_batch.shape[0], dtype=torch.long, device=device) * ddim_timestep[i+1]
            timesteps_batch = torch.ones(X_t_batch.shape[0], dtype=torch.long, device=device) * ddim_timestep[i]
            X_t_batch = Denoising_ddim(model, DS, X_t_batch, timesteps_batch, key_data,
                                      start_at_T=True if ddim_timestep[i+1] == 0 else False,
                                       t_prev=prev,eta=0.00)

        # try:
        #     # 1. 提取数据副本 (200, 48)
        #     # 假设我们关注第0个特征 (num_nf=0)，如果有多特征需调整
        #     temp_samples = X_t_batch[:, :, 0].detach().cpu().numpy()
        #     # 处理小于0的值 (保持与主逻辑一致)
        #     temp_samples[temp_samples < 0] = 0.0
        #
        #     # 提取真实值
        #     temp_truth = label[:, :, 0].detach().cpu().numpy().reshape(-1)
        #
        #     # 2. 调用聚类函数
        #     extract_and_save_scenarios(temp_samples, temp_truth, index)
        #
        # except Exception as e:
        #     print(f"  [Warning] 聚类模块出错，跳过: {e}")
        downRate = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45])
        # downRate = np.array([0.05, 0.1, 0.15, 0.2])
        upperRate = 1 - downRate
        X_t_batch_init = X_t_batch
        label_init = label

        change = [0.000] * 9

        num_nf=0
        X_t_batch = X_t_batch_init[:,:,num_nf].cpu().reshape((noise_num,-1))
        under_zero = X_t_batch<0
        X_t_batch[under_zero] = 0.0

        label = label_init[:,:,num_nf].cpu().reshape((-1))

        X_t_batch = X_t_batch.transpose(0, 1)
        # shape为（48，200）


        upperList = []
        downList = []
        for j in range(X_t_batch.shape[0]):

            upper = np.zeros_like(upperRate)
            down = np.zeros_like(downRate)
            temp = X_t_batch[j, :].reshape(-1)

            # mu, sigma = temp.mean().item() , temp.std().item()
            # kde = stats.gaussian_kde(temp)
            # 添加高斯分布的数据，融合两个分布的预测结果
            if add_norm:
                # xs = np.linspace(0, 1, num=200)
                # mode = xs[kde(xs).argmax()] # 众数
                gd_data = stats.norm(loc=gd_mean[0, j, num_nf].cpu(), scale=gd_std[0, j, num_nf].cpu())
                # gd_data = stats.norm(loc=mode, scale=gd_std[0, j, num_nf].cpu())
                gd_data = gd_data.rvs(noise_num)  # 采样200个点
                gd_data = torch.Tensor(gd_data)
                gd_data[gd_data < 0] = 0.0
                temp = torch.cat((temp, gd_data))

                # temp,_ = temp.sort(dim=0)
                # temp = temp[int(noise_num*0.5):int(noise_num*1.5)]


            kde = stats.gaussian_kde(temp)
            # kde.set_bandwidth(bw_method=(gd_std[0, j, num_nf].cpu()*2.0).item()) # 效果不好

            for z in range(downRate.shape[0]):
                down[z] = find_coverage_range(downRate[z],kde,temp.min().item() - 1,temp.max().item()+1) * (1 - 0.01 * change[z])
                down[z] = 0 if down[z]<0 else down[z]

            for z in range(downRate.shape[0]):
                upper[z] = find_coverage_range(upperRate[z],kde,temp.min().item() - 1,temp.max().item()+1) * (1 + 0.01 * change[z])
                upper[z] = 0 if upper[z] < 0 else upper[z]


            upperList.append(upper)
            downList.append(down)
        # label = label.reshape(-1)
        #--------------------------------------------------
        #按照下面的存储，第一行是标签，二三行是90概率的
        save_flag = 1
        if save_flag:
            inverse_norm = 76.39
            qList = []
            qList.append(np.array(label)*inverse_norm)
            for q in range(9):
                temp = [x[q] for x in upperList]
                temp = np.array(temp)*inverse_norm
                qList.append(temp)
                temp = [x[q] for x in downList]
                temp = np.array(temp)*inverse_norm
                qList.append(temp)
            qList = np.array(qList)
            np.savetxt('./data/数据Diff_'+str(index)+'.csv', qList,delimiter=',')
        # --------------------------------------------------

        Sw = []
        PICP = []
        Aw = []
        flag = []
        PICE = []
        showData90 = np.zeros((label.shape[0],2))
        showData80 = np.zeros((label.shape[0], 2))
        showData70 = np.zeros((label.shape[0], 2))
        showData60 = np.zeros((label.shape[0], 2))
        showData50 = np.zeros((label.shape[0], 2))
        MPICD = np.zeros((len(downRate), label.shape[0], 2))

        for z in range(upperList[0].shape[0]):
            id = z
            Sw_temp = 0
            flag_temp = 0
            Aw_temp = 0
            cover_count = 0
            for i in range(label.shape[0]): #目前是48
                max = upperList[i][id]
                min = downList[i][id]
                if z == 0:
                    showData90[i,0] = max
                    showData90[i,1] = min
                elif z == 1:
                    showData80[i,0] = max
                    showData80[i,1] = min
                elif z == 2:  # 70%
                    showData70[i, 0] = max
                    showData70[i, 1] = min
                elif z == 3:  # 60%
                    showData60[i, 0] = max
                    showData60[i, 1] = min
                elif z == 4:  # 50%
                    showData50[i, 0] = max
                    showData50[i, 1] = min
                MPICD[z, i, 0] = max
                MPICD[z, i, 1] = min

                if label[i]>=min and label[i]<=max:
                    flag_temp = flag_temp + 1 - (1- (id + 1) *0.1)
                    cover_count += 1
                else:
                    flag_temp = flag_temp + 0 - (1- (id + 1) *0.1)

                a = 0
                b = 0
                if label[i]<min:
                    a = 1
                elif label[i]>max:
                    b = 1


                Sw_temp = Sw_temp + (max - min) + 1/ downRate[z] * (min - label[i]) * a + 1/downRate[z] * (label[i] - max) * b

                Aw_temp = Aw_temp + (max - min)


            Sw.append(Sw_temp)
            flag.append(round(flag_temp/ label.shape[0],4))
            Aw.append(round(Aw_temp/ label.shape[0],4))

            coverage_rate = cover_count / label.shape[0]
            PICP.append(round(coverage_rate, 4))

            gamma = 1-(id + 1) * 0.1
            # pice = abs(coverage_rate - gamma)  # <- PICE 计算公式
            pice = coverage_rate - gamma # <- PICE 计算公式
            PICE.append(round(pice, 4))

        flagList.append(flag)
        SwList.append(Sw)
        AwList.append(Aw)
        idList.append(index)
        PICEList.append(PICE)

        tempLabel = np.array(label)
        MPICD90 = showData90.mean(axis=1)  # mean PI centre deviation
        MPICD80 = showData80.mean(axis=1)
        MPICD90 = (np.abs(MPICD90 - tempLabel)).mean()
        MPICD80 = (np.abs(MPICD80 - tempLabel)).mean()
        MPICD90List.append(MPICD90)
        MPICD80List.append(MPICD80)

        # 每个百分比都进行计算，这样子就可以挑选需要的输出了
        tempLabel = tempLabel.reshape((1, tempLabel.shape[0])).repeat(len(downRate), 0)
        MPICD = MPICD.mean(axis=2)
        MPICD = (np.abs(MPICD - tempLabel)).mean(axis=1)
        MPICDList.append(MPICD)

        X_t_batch = X_t_batch.transpose(0, 1)
        #绘制图片
        myPlot(label[:].cpu(), showData90[:, 0].reshape(-1), showData90[:, 1].reshape(-1),
               showData80[:, 0].reshape(-1), showData80[:, 1].reshape(-1),
               showData70[:, 0].reshape(-1), showData70[:, 1].reshape(-1),
               showData60[:, 0].reshape(-1), showData60[:, 1].reshape(-1),
               showData50[:, 0].reshape(-1), showData50[:, 1].reshape(-1),
               "Confidence_Interval", count)
        z = abs(label[:] - X_t_batch[0, :])
        # acc = z / (label[:]+1e-7) * label/(label + 1e-7)
        # temp1 = round(sum(acc).item() / label.shape[0] * 100,4)
        temp1 = round(sum(z).item() / sum(label).item() * 100, 4)
        # weather = weather.cpu()

        length = label.shape[0]
        outputs = X_t_batch.mean(dim=0)

        z1 = abs(label - outputs[:])
        z2 = pow(z1, 2)
        rm = math.sqrt(sum(z2.reshape(-1)) / length)
        zz1 = abs(label - sum(label) / length)
        zz2 = pow(zz1, 2)
        temp_r = 1 - sum(z2.reshape(-1)) / sum(zz2.reshape(-1))
        # x = z1 / (label + 1e-7) * label/(label + 1e-7)
        # temp2 = round(sum(x).item() / length * 100,4)
        # temp2 = round(sum(z1).item() / sum(label).item() * 100, 4)
        temp2 = round(sum(z1).item() / length, 4) # MAE
        # print('label',label[:])
        # print('预测',X_t_batch[0, :])
        # print(z1)
        mape.append(temp2)
        rmse.append(rm)
        r2.append(temp_r)

        # 下面这个输出所有指标
        print(count,temp_r, temp2, flag)
        upper90 = showData90[:, 0].reshape(-1)  # 90%置信区间的上限
        down90 = showData90[:, 1].reshape(-1)  # 90%置信区间的下限

        upper80 = showData80[:, 0].reshape(-1)  # 80%置信区间的上限
        down80 = showData80[:, 1].reshape(-1)  # 80%置信区间的下限

        upper70 = showData70[:, 0].reshape(-1)  # 70%置信区间的上限
        down70 = showData70[:, 1].reshape(-1)  # 70%置信区间的下限

        upper60 = showData60[:, 0].reshape(-1)  # 60%置信区间的上限
        down60 = showData60[:, 1].reshape(-1)  # 60%置信区间的下限

        upper50 = showData50[:, 0].reshape(-1)  # 50%置信区间的上限
        down50 = showData50[:, 1].reshape(-1)  # 50%置信区间的下限
        truth = label
        MEAN = outputs

        # 调用函数分别计算每个置信区间的调频容量
        daily_capacity_90upper = calculate_exceed_capacity(upper=upper90)
        daily_capacity_90down = calculate_exceed_capacity(down=down90)

        daily_capacity_80upper = calculate_exceed_capacity(upper=upper80)
        daily_capacity_80down = calculate_exceed_capacity(down=down80)

        daily_capacity_70upper = calculate_exceed_capacity(upper=upper70)
        daily_capacity_70down = calculate_exceed_capacity(down=down70)

        daily_capacity_60upper = calculate_exceed_capacity(upper=upper60)
        daily_capacity_60down = calculate_exceed_capacity(down=down60)

        daily_capacity_50upper = calculate_exceed_capacity(upper=upper50)
        daily_capacity_50down = calculate_exceed_capacity(down=down50)

        daily_capacity_truth = calculate_exceed_capacity(truth=truth)
        daily_capacity_MEAN = calculate_exceed_capacity(MEAN=MEAN)

        daily_capacity_90upper_list.append(daily_capacity_90upper)
        daily_capacity_90down_list.append(daily_capacity_90down)

        daily_capacity_80upper_list.append(daily_capacity_80upper)
        daily_capacity_80down_list.append(daily_capacity_80down)

        daily_capacity_70upper_list.append(daily_capacity_70upper)
        daily_capacity_70down_list.append(daily_capacity_70down)

        daily_capacity_60upper_list.append(daily_capacity_60upper)
        daily_capacity_60down_list.append(daily_capacity_60down)

        daily_capacity_50upper_list.append(daily_capacity_50upper)
        daily_capacity_50down_list.append(daily_capacity_50down)
        daily_capacity_truth_list.append(daily_capacity_truth)
        daily_capacity_MEAN_list.append(daily_capacity_MEAN)
        # 输出每个置信区间的调频容量
        print(f"90%置信区间上界: {daily_capacity_90upper}")
        print(f"90%置信区间下界: {daily_capacity_90down}")
        print(f"80%置信区间上界: {daily_capacity_80upper}")
        print(f"80%置信区间下界: {daily_capacity_80down}")
        print(f"70%置信区间上界: {daily_capacity_70upper}")
        print(f"70%置信区间下界: {daily_capacity_70down}")
        print(f"60%置信区间上界: {daily_capacity_60upper}")
        print(f"60%置信区间下界: {daily_capacity_60down}")
        print(f"50%置信区间上界: {daily_capacity_50upper}")
        print(f"50%置信区间下界: {daily_capacity_50down}")
        print(f"点预测: {daily_capacity_MEAN}")
        print(f"真实值: {daily_capacity_truth}")
        print(PICE)
        count += 1

    mean_mape = sum(mape) / len(mape)
    mean_rmse = sum(rmse) / len(rmse)
    mean_r2 = sum(r2) / len(r2)
    mean_daily_capacity_90upper = np.mean(daily_capacity_90upper_list)
    mean_daily_capacity_90down = np.mean(daily_capacity_90down_list)
    mean_daily_capacity_80upper = np.mean(daily_capacity_80upper_list)
    mean_daily_capacity_80down = np.mean(daily_capacity_80down_list)
    mean_daily_capacity_70upper = np.mean(daily_capacity_70upper_list)
    mean_daily_capacity_70down = np.mean(daily_capacity_70down_list)
    mean_daily_capacity_60upper = np.mean(daily_capacity_60upper_list)
    mean_daily_capacity_60down = np.mean(daily_capacity_60down_list)
    mean_daily_capacity_50upper = np.mean(daily_capacity_50upper_list)
    mean_daily_capacity_50down = np.mean(daily_capacity_50down_list)
    mean_daily_capacity_truth = np.mean(daily_capacity_truth_list)
    mean_daily_capacity_MEAN = np.mean(daily_capacity_MEAN_list)
    ComputePossible(flagList, SwList, AwList, PICEList)
    # ComputeError(np.array(MPICDList))
    print(f"\n90%置信区间上界: {mean_daily_capacity_90upper}")
    print(f"90%置信区间下界: {mean_daily_capacity_90down}")
    print(f"80%置信区间上界: {mean_daily_capacity_80upper}")
    print(f"80%置信区间下界: {mean_daily_capacity_80down}")
    print(f"70%置信区间上界: {mean_daily_capacity_70upper}")
    print(f"70%置信区间下界: {mean_daily_capacity_70down}")
    print(f"60%置信区间上界: {mean_daily_capacity_60upper}")
    print(f"60%置信区间下界: {mean_daily_capacity_60down}")
    print(f"50%置信区间上界: {mean_daily_capacity_50upper}")
    print(f"50%置信区间下界: {mean_daily_capacity_50down}")
    print(f"点预测: {mean_daily_capacity_MEAN}")
    print(f"真实值: {mean_daily_capacity_truth}")
    print(f"\n平均 MAE: {mean_mape:.4f} 平均 rmse {mean_rmse:.4f} 平均 r2 {mean_r2:.4f}")

    return sum(mape) / len(mape)
