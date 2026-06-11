import os
import numpy as np
from matplotlib import pyplot
import time
from sklearn.preprocessing import MinMaxScaler
import math
import os
# os.environ["CUDA_VISIBLE_DEVICES"]="-1"
from DataProcess import data_process
import torch
from tqdm import tqdm
from model_torch import *
from config import cfg_mnet
import torch.nn as nn
import torch.utils.data
from SolarDataset import clip_dataset
import sys
import torchvision
import random
from scipy.optimize import brentq
from torch.autograd import Variable
from torch import autograd
from MYutils import *

def calculate_gradient_penalty(D, real_images, fake_images,Dcon):
    eta = torch.FloatTensor(real_images.shape[0], 1).uniform_(0, 1)
    eta = eta.expand(real_images.shape[0], real_images.size(1))
    eta = eta.cuda()

    interpolated = eta * real_images + ((1 - eta) * fake_images)

    interpolated = interpolated.cuda()

    # define it to calculate gradient
    interpolated = Variable(interpolated, requires_grad=True)

    # calculate probability of interpolated examples
    prob_interpolated = D(interpolated,Dcon)

    # calculate gradients of probabilities with respect to examples
    gradients = autograd.grad(outputs=prob_interpolated, inputs=interpolated,
                              grad_outputs=torch.ones(
                                  prob_interpolated.size()).cuda(),
                              create_graph=True, retain_graph=True)[0]

    grad_penalty = ((gradients.norm(2, dim=1) - 1) ** 2).mean() * 6
    return grad_penalty


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def find_coverage_range(target_coverage, kde, lower_bound, upper_bound):
    # 定义一个函数，该函数返回一个区间，使得该区间的积分值等于目标覆盖率
    def objective_function(x):
        return kde.integrate_box_1d(-np.inf, x) - target_coverage

    result = brentq(objective_function, lower_bound, upper_bound)
    return result


class train():
    def __init__(self):
        self.config = cfg_mnet
        return

    def train_one(self, model_name="TCN_LSTM", file_path="total.xlsx", train_label=True, pra1=None, pra2=None):
        set_seed(43)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)

        # 步骤1：数据归一化与预处理，建议与clip_dataset配合
        # 1.1 数据归一化（如果你的clip_dataset内部没有自动做归一化，这里需显示处理）
        dp = data_process()
        dp.data_norm(file_path)  # 此处只需传入文件路径即可，dp会保存scaler等状态

        # 1.2 构建train、test数据集对象
        dataset_train = clip_dataset("train", self.config, dp)
        dataloader_train = torch.utils.data.DataLoader(
            dataset_train, batch_size=self.config['batch_size'], shuffle=True, num_workers=1
        )

        dataset_test = clip_dataset("test", self.config, dp)
        dataloader_test = torch.utils.data.DataLoader(
            dataset_test, batch_size=1, shuffle=False, num_workers=1
        )

        # 2. 模型与优化器等初始化流程不变
        G = GNet()
        D = DNet()
        G.to(device)
        D.to(device)

        load_path = self.config['load_path']
        epo_start = 0
        tag = 0
        if tag:
            G = torch.load("./log/G.pth")
            D = torch.load("./log/D.pth")
            print("加载模型成功")

        G_optimizer = torch.optim.Adam(G.parameters(), lr=self.config['learning_rate'])
        D_optimizer = torch.optim.Adam(D.parameters(), lr=self.config['learning_rate'] * 0.2)

        DLoss = nn.BCELoss()
        GLoss1 = nn.MSELoss()
        GLoss2 = nn.CosineSimilarity(dim=1)

        log_path = self.config["log_path"]
        if os.path.exists(log_path) == False:
            os.mkdir(log_path)
        grade = 1
        epoch = 1000
        critic_iter = 5

        if train_label == True:
            for epo in range(epo_start + 1, epoch):
                print("这是第" + str(epo) + "次训练")
                G.train()
                D.train()
                loss_all = 0

                bar_train = tqdm(dataloader_train, colour="GREEN", ncols=100, file=sys.stdout)
                # for index, (power, img, weather, key_data, label) in enumerate(bar_train):
                #     # 如clip_dataset返回的shape与旧代码不一致，这里可做reshape处理
                #     power = power.float().reshape((label.shape[0], -1)).to(device)
                #     img = img.float().to(device)
                #     weather = weather.float().to(device)
                #     label = label.float().reshape((label.shape[0], -1)).to(device)
                #     key_data = key_data.float().to(device)
                #
                #     con = torch.cat([key_data, weather[:, -1, :]], dim=1)
                #     Dcon = torch.cat([con, con], dim=0)
                for index, (solar,feature) in enumerate(bar_train):
                    label = solar.transpose(1, 2).to(device)
                    label = label.squeeze(-1)
                    weather = feature.permute(0, 2, 3, 1).to(device)
                    b, t, _, _ = weather.shape
                    weather = weather.reshape((b, t, -1))
                    con = weather[:, -1, :]
                    Dcon = torch.cat([con, con], dim=0)


                    # ---- 训练判别器 ----
                    for name, parameter in G.named_parameters():
                        parameter.requires_grad = False

                    for j in range(critic_iter):
                        D_optimizer.zero_grad()
                        fake = torch.rand((label.shape[0], 48), device=device)

                        fake = G(fake, con)
                        ClassLabel = torch.zeros((int(label.shape[0] * 2)), device=device)
                        ClassLabel[:label.shape[0]] = 1

                        allData = torch.cat((label, fake), dim=0)

                        outClass = D(allData, Dcon)
                        loss1 = DLoss(outClass, ClassLabel.unsqueeze(1))
                        gradient_penalty = calculate_gradient_penalty(D, label, fake, con)
                        loss = loss1 + gradient_penalty
                        loss.backward()
                        D_optimizer.step()

                    # ---- 训练生成器 ----
                    for name, parameter in G.named_parameters():
                        parameter.requires_grad = True

                    G_optimizer.zero_grad()
                    fake = torch.rand((label.shape[0], 48), device=device)
                    fake = G(fake, con)
                    loss2 = GLoss1(fake, label)
                    loss3 = GLoss2(fake, label).mean()
                    loss = loss2
                    loss.backward()
                    G_optimizer.step()
                    loss_all += loss
                    bar_train.set_postfix({"train_loss1": round(loss1.item(), 4),
                                           "train_loss2": round(loss2.item(), 4),
                                           "train_loss3": round(loss3.item(), 4)})
                    bar_train.update(1)

                # ---- 验证/测试流程与原先一致 ----
                if epo % 5 == 0:
                    mape = 0
                    with torch.no_grad():
                        D.eval()
                        G.eval()
                        bar_test = tqdm(dataloader_test, colour="YELLOW", ncols=100, file=sys.stdout)
                        for index, (solar, feature) in enumerate(bar_train):
                            label = solar.transpose(1, 2).to(device)
                            label = label.squeeze(-1)
                            weather = feature.permute(0, 2, 3, 1).to(device)
                            b, t, _, _ = weather.shape
                            weather = weather.reshape((b, t, -1))
                            con = weather[:, -1, :]
                            fake_input = torch.rand((label.shape[0], 48), device=device)

                            fake = G(fake_input, con)

                            fake = G(fake, con)

                            outputs = fake.cpu()
                            label = label.cpu()
                            outputs = outputs.mean(dim=0)
                            label = label[0, :]
                            z1 = abs(label - outputs)
                            x = z1 / label
                            mape = mape + x.mean().item()
                            acc = mape / (index + 1)
                            bar_test.set_postfix({"mape": round(acc, 4)})
                            bar_test.update(1)
                        if grade > acc:
                            grade = acc
            torch.save(G, log_path + "/G.pth")
            torch.save(D, log_path + "/D.pth")
            print("准确率：", grade)


    def test(self,file_path="total.xlsx"):
        set_seed(43)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)

        # 步骤1：数据归一化与预处理，建议与clip_dataset配合
        # 1.1 数据归一化（如果你的clip_dataset内部没有自动做归一化，这里需显示处理）
        dp = data_process()
        dp.data_norm(file_path)  # 此处只需传入文件路径即可，dp会保存scaler等状态

        # 1.2 构建train、test数据集对象
        dataset_train = clip_dataset("train", self.config, dp)
        dataloader_train = torch.utils.data.DataLoader(
            dataset_train, batch_size=self.config['batch_size'], shuffle=True, num_workers=1
        )

        dataset_test = clip_dataset("test", self.config, dp)
        dataloader_test = torch.utils.data.DataLoader(
            dataset_test, batch_size=1, shuffle=False, num_workers=1
        )

        G = GNet()
        D = DNet()
        G.to(device)
        D.to(device)

        G.eval()
        D.eval()

        load_path = self.config['load_path']
        epo_start = 0
        tag=0
        if tag :
            G = torch.load("./log/G.pth")
            D = torch.load("./log/D.pth")
            print("加载模型成功")

        dataset = clip_dataset("val", self.config)
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False,num_workers=0)
        noise_num = 200
        flagList = []
        SwList = []
        AwList = []


        # model_LSTM = torch.load("./log/best_1122_LSTM3.pth")
        model_LSTM = torch.load("./log/iTModel_key.pth")
        model_LSTM.eval()
        dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=False, num_workers=0)
        X_0_batch, img, weather, key_data, label = next(iter(dataloader))
        X_0_batch = np.array(X_0_batch, dtype=np.float32)
        weather = np.array(weather, dtype=np.float32)
        img = np.array(img, dtype=np.float32)
        X_0_batch = torch.from_numpy(X_0_batch).to(device)
        weather = torch.from_numpy(weather).to(device)
        img = torch.from_numpy(img).to(device)
        with torch.no_grad():
            key_datas = model_LSTM(X_0_batch, weather, img)
            # key_datas, _ = model_LSTM(X_0_batch, weather, img, pra=5) # 1118的为5，1122的为6


        from scipy import stats
        # xList = np.linspace(0.0, 1.0, num=2002*2)
        downRate = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45])
        upperRate = 1 - downRate
        mape = []
        # f = open("./log/log_id.txt", "r")
        # idList = f.read().splitlines()
        # idList = [int(x) for x in idList]
        # tempList = []
        # outputList = [55]

        # outputList = [19, 20, 21, 22, 23, 24, 58, 77]
        outputList = [24, 58]#[33,63,89]
        for index, (power, img, weather, key_data, label) in enumerate(dataloader_test):
            if index not in outputList:
                continue

            power = np.array(power, dtype=np.float32).reshape((label.shape[0], -1))
            img = np.array(img, dtype=np.float32)
            weather = np.array(weather, dtype=np.float32)
            label = np.array(label, dtype=np.float32).reshape((label.shape[0], -1))
            key_data = np.array(key_data, dtype=np.float32)

            img = torch.from_numpy(img).to(device)
            label = torch.from_numpy(label).to(device)
            power = torch.from_numpy(power).to(device)
            weather = torch.from_numpy(weather).to(device)
            key_data = torch.from_numpy(key_data).to(device)


            key_data = key_datas[index, :].reshape((1, -1))
            con = torch.cat([key_data, weather[:, -1, :]], dim=1)

            fake = torch.rand((noise_num, 64), device=device)
            con = con.expand(fake.shape[0], con.shape[1])
            with torch.no_grad():
                fake = G(fake, con)  # 产生假数据

            X_t_batch = fake.cpu().reshape((noise_num, -1))
            # X_t_batch[:, 20] = (X_t_batch[:, 19] + X_t_batch[:, 21]) / 2

            label = label.cpu().reshape((label.shape[0], -1))


            X_t_batch = X_t_batch.transpose(0, 1)

            upperList = []
            downList = []

            rate = [0.0] * 9


            for j in range(X_t_batch.shape[0]):

                upper = np.zeros_like(upperRate)
                down = np.zeros_like(downRate)
                temp = X_t_batch[j, :].reshape(-1)

                kde = stats.gaussian_kde(temp)

                for z in range(downRate.shape[0]):
                    down[z] = find_coverage_range(downRate[z], kde, temp.min().item() - 1, temp.max().item() + 1) * (1 - rate[z])

                for z in range(downRate.shape[0]):
                    upper[z] = find_coverage_range(upperRate[z], kde, temp.min().item() - 1, temp.max().item() + 1)* (1 + rate[z])

                upperList.append(upper)
                downList.append(down)

            label = label.reshape(-1)

            # --------------------------------------------------
            # 按照下面的存储，第一行是标签，二三行是90概率的
            save_flag = 0
            if save_flag:
                inverse_norm = 13.6
                qList = []
                qList.append(np.array(label) * inverse_norm)
                for q in range(9):
                    temp = [x[q] for x in upperList]
                    temp = np.array(temp) * inverse_norm
                    qList.append(temp)
                    temp = [x[q] for x in downList]
                    temp = np.array(temp) * inverse_norm
                    qList.append(temp)
                qList = np.array(qList)
                np.savetxt('./data2/数据CGAN_' + str(index) + '.csv', qList, delimiter=',')
                # exit(0)
            # --------------------------------------------------



            Sw = []
            Aw = []
            flag = []
            showData = np.zeros((label.shape[0], 2))
            for z in range(upperList[0].shape[0]):
                id = z
                Sw_temp = 0
                flag_temp = 0
                Aw_temp = 0
                for i in range(label.shape[0]):
                    max = upperList[i][id]
                    min = downList[i][id]
                    if z == 0:
                        showData[i, 0] = max
                        showData[i, 1] = min
                    if label[i] >= min and label[i] <= max:
                        flag_temp = flag_temp + 1 - (1 - (id + 1) * 0.1)
                    else:
                        flag_temp = flag_temp + 0 - (1 - (id + 1) * 0.1)

                    a = 0
                    b = 0
                    if label[i] < min:
                        a = 1
                    elif label[i] > max:
                        b = 1

                    Sw_temp = Sw_temp + (max - min) + 1 / downRate[z] * (min - label[i]) * a + 1 / downRate[z] * (
                                label[i] - max) * b

                    Aw_temp = Aw_temp + (max - min)

                Sw.append(Sw_temp)
                flag.append(round(flag_temp/ label.shape[0],4))
                Aw.append(Aw_temp / label.shape[0])

            # Sw = abs(Sw / label.shape[0] / upperList[0].shape[0])

            # flag = abs(flag / label.shape[0] / upperList[0].shape[0])
            # flag = abs(flag / label.shape[0])
            if abs(flag[0]) < 1:
                flagList.append(flag)
                SwList.append(Sw)
                AwList.append(Aw)

            X_t_batch = X_t_batch.transpose(0, 1)
            z = abs(label[:] - X_t_batch.mean(dim=0))
            acc = z / label[:]
            temp2 = sum(acc) / label.shape[0] * 100
            print(index,temp2,flag)
            mape.append(temp2.item())

            myPlot(label[:].cpu(), showData[:, 0].reshape(-1), showData[:, 1].reshape(-1), "CGAN", index)


        print("准确率：",sum(mape)/len(mape))
        ComputePossible(flagList, SwList, AwList)



if __name__ == '__main__':
    my_train = train()
    my_train.train_one(model_name="manyLSTM", train_label=True)
    my_train.test()
