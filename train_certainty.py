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
# from DataProcessZju import data_process
import torch
from tqdm import tqdm
# from Model import CertaintyTransformer
# name_global = "CertaintyTransformer"
from Model import CertaintyTimeMixer as CertaintyTransformer
name_global = "CertaintyTimeMixer"


from config import cfg
import torch.nn as nn
import torch.utils.data
from SolarDataset import clip_dataset
import sys
import torchvision
import random
from scipy.optimize import brentq
# from pinballLoss import MleLoss
from MYutils import *

cfg['epoch'] = 200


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
        self.config = cfg


    def train_one(self,train_label=True):
        set_seed(43)

        dp = data_process()
        dp.data_norm(cfg["name"])

        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)

        model = CertaintyTransformer()
        model.to(device)

        load_path = self.config['load_path']
        epo_start = 0
        tag = 0
        if tag:
            model = torch.load("./log/"+name_global+".pth")
            print("加载模型成功")


        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config['learning_rate'],weight_decay=0.2)
        # optimizer = torch.optim.Adam(model.parameters(), lr=self.config['learning_rate'])
        HLoss = nn.HuberLoss(reduction="mean")

        # criterion = nn.MSELoss()
        epoch = self.config['epoch']

        # dataset = new_face_dataset("mobile_train.txt")  # Dataset部分自定义过的face_dataset
        dataset = clip_dataset("train", self.config,dp)
        dataloader_train = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True,
                                                       num_workers=0)

        # dataset = new_face_dataset("mobile_test.txt")  # Dataset部分自定义过的face_dataset
        dataset = clip_dataset("test", self.config,dp)
        # Dataset传递给DataLoader
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False,
                                                      num_workers=0)

        log_path = self.config["log_path"]
        if os.path.exists(log_path) == False:
            os.mkdir(log_path)
        grade = 1


        if train_label==True:
            for epo in range(epo_start + 1, epoch):
                # print("这是第"+str(epo)+"次训练")

                model.train()
                loss_all = 0
                bar_train = tqdm(dataloader_train, colour="GREEN", ncols=100, file=sys.stdout)
                for index, (solar,feature) in enumerate(bar_train):
                    label = solar.transpose(1, 2).to(device)
                    # feature.shape=[b, 2, 96, 13]
                    key_data = feature.permute(0, 2, 3, 1).to(device)
                    b, t, _, _ = key_data.shape
                    key_data = key_data.reshape((b, t, -1))

                    optimizer.zero_grad()

                    output = model(key_data)

                    loss = HLoss(output,label)

                    loss.backward()
                    optimizer.step()

                    loss_all += loss
                    bar_train.set_postfix({"epoch":str(epo),
                                           "train_loss": round(loss.item(), 4)})
                    bar_train.update(1)

                if epo % 5 == 0:

                    with torch.no_grad():
                        model.eval()
                        bar_test = tqdm(dataloader_test, colour="YELLOW", ncols=100, file=sys.stdout)
                        for index, (solar,feature) in enumerate(bar_test):
                            label = solar.transpose(1, 2).to(device)
                            # feature.shape=[b, 2, 96, 13]
                            key_data = feature.permute(0, 2, 3, 1).to(device)
                            b, t, _, _ = key_data.shape
                            key_data = key_data.reshape((b, t, -1))

                            output = model(key_data)

                            loss = HLoss(output, label)
                            mape = (abs(output-label)/(label+1e-7) * (label)/(label+1e-7)).mean()
                            bar_test.set_postfix({"loss": round(loss.item(), 4),
                                                  "mape":round(mape.item(),4)})
                            bar_test.update(1)
                            if grade > loss.item():
                                grade = loss.item()
                                torch.save(model, log_path + "/"+name_global+".pth")
        # torch.save(model, log_path + "/GdTransformer.pth")
        print("损失值：",grade)


    def test(self):
        set_seed(43)
        dp = data_process()
        dp.data_norm(cfg["name"])
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)
        model = CertaintyTransformer()
        model.to(device)
        tag = 1
        if tag:
            model = torch.load("./log/"+name_global+".pth")
            print("加载模型成功")

        dataset = clip_dataset("test", self.config,dp)
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False,
                                                      num_workers=0)


        with (torch.no_grad()):
            model.eval()
            count = 0
            for index, (solar,feature) in enumerate(dataloader_test):
                label = solar.transpose(1, 2).to(device)
                # feature.shape=[b, 2, 96, 13]
                key_data = feature.permute(0, 2, 3, 1).to(device)
                b, t, _, _ = key_data.shape
                key_data = key_data.reshape((b, t, -1))
                start = time.time()
                output = model(key_data)
                end = time.time()
                print("使用时间：", (end - start))
                start_plot,end_plot = 0,48
                count = 0
                for i in range(label.shape[0]):
                    for j in range(label.shape[2]):
                        tempLabel = label[i,:,j].cpu()
                        tempPre = output[i,:,j].cpu()
                        ac1 = (torch.abs(tempLabel-tempPre)/(tempPre+1e-7) * (tempLabel)/(tempLabel+1e-7)).mean()
                        ac2 = (torch.abs(tempLabel - tempPre) / (tempLabel + 1e-7) * (tempLabel) / (
                                    tempLabel + 1e-7)).mean()
                        print(count,i,j,ac1.item(),ac2.item())
                        twoPlot(tempLabel.reshape(-1)[start_plot:end_plot],
                               tempPre.reshape(-1)[start_plot:end_plot],name_global,count)
                        count += 1



if __name__ == '__main__':
    my_train = train()
    my_train.train_one(train_label=True)
    my_train.test()

