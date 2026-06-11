import os
import openpyxl
import numpy as np
from matplotlib import pyplot
import pandas as pd
import time
import math
import os
import torch
from tqdm import tqdm
# from Model import iTModel
# from Model import UNet as iTModel
# from Model import UNet2 as iTModel
from Model import UNet3 as iTModel
from config import cfg
import torch.nn as nn
import torch.utils.data
from SolarDataset import clip_dataset
import sys
import torchvision
import random
from DDPM import *
from DataProcess import data_process
from MYutils import smart_optimizer
from torch.nn import HuberLoss
from LSTM import LSTMAttentionModel

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.benchmark = True

class train():
    def train_one(self,train_label=True,config=cfg):
        self.config = config
        set_seed(43)
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)
        model = iTModel()

        model.to(device)
        load_path = self.config['load_path']
        epo_start = 0
        # model = torch.load("./log/last_13datas2.pth")
        if load_path != "":
            state_dict = torch.load(self.config['load_path'], map_location='cpu')
            state_dict = state_dict.state_dict()
            model.load_state_dict(state_dict, strict=False)
            print("加载模型成功")

        noTrain = "pointModel"
        for name, parameter in model.named_parameters():
            parameter.requires_grad = True
            if noTrain in name:
                parameter.requires_grad = False
                print("冻结层",name)

        # optimizer = torch.optim.AdamW(model.parameters(), lr=self.config['learning_rate'],weight_decay=0.5)
        optimizer = smart_optimizer(model, "AdamW", lr=self.config['learning_rate'], decay=0.2)
        # optimizer = torch.optim.Adam([{"params": model.parameters()}, {"params": rate}],
        #                              lr=self.config['learning_rate'])
        adjust_lr_rate = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, cfg['epoch'], eta_min=self.config['learning_rate']*0.01, last_epoch=-1)

        epoch = self.config['epoch']
        dp = data_process()
        dp.data_norm(cfg["name"])
        dataset = clip_dataset("train", self.config,dp)
        mv = dataset.mv
        dataloader_train = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True,
                                                       num_workers=2)
        val_dataset = clip_dataset("val", self.config, dp)
        val_dataloader = torch.utils.data.DataLoader(val_dataset, batch_size=self.config['batch_size'], shuffle=False,
                                                     num_workers=2)
        criterion = nn.HuberLoss()

        # dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False,
        #                                               num_workers=0)

        log_path = self.config["log_path"]
        if os.path.exists(log_path) == False:
            os.mkdir(log_path)

        DS = Diffusion_setting(num_diffusion_timesteps=1000, img_shape=(dataset.solar.shape[-1],1), device=device)

        mean_loss = 1

        if train_label==True:
            for epo in range(epo_start + 1, epoch+1):
                # temp_loss = train_one_epoch(model, DS, dataloader_train, optimizer, criterion, epo, total_epochs=epoch, timesteps=1000, device=device)
                temp_loss = train_one_epoch2(model, DS, dataloader_train, optimizer, criterion, epo, total_epochs=epoch,
                                            timesteps=1000, device=device)
                # val_loss = validate_one_epoch2(model, DS, val_dataloader, criterion, epo, epoch, timesteps=1000,
                #                                device=device)
                # with open(os.path.join(log_path, "log_iTmodel.txt"), "a") as f:
                #     f.write(f"Epoch {epo} | Train Loss: {temp_loss:.4f} | Val Loss: {val_loss:.4f}\n")


                # if mean_loss>temp_loss:
                f = open(log_path + "/log_iTmodel.txt", "a")
                mean_loss = temp_loss
                # torch.save(model, log_path + "/best.pth")  # 训练完1个epo之后就保存一次
                f.write("第"+str(epo)+"次训练的mean_loss:"+str(mean_loss)+"\n")
                f.close()
                if temp_loss != temp_loss:
                    print(temp_loss)
                    break

                adjust_lr_rate.step()

                # if epo % 1==0 and epo!=0:
                #     torch.save(model, log_path + "/iTmodel.pth")  # 训练完1000个epo之后就保存一次
                if epo % 1==0 and epo!=0:
                    torch.save(model, log_path + "/iTmodel_"+str(epo)+".pth")
        dataset = clip_dataset("test", self.config,dp)
        # reverse_diffusion2(model, DS, dataset, timesteps=100, device=device,mv=mv) #默认是80
        reverse_diffusion2(model, DS, dataset, timesteps=100, device=device, mv=mv,
                           idx_slice=range(0, 15), title_hint="前15天")
        reverse_diffusion2(model, DS, dataset, timesteps=100, device=device, mv=mv,
                           idx_slice=range(15, len(dataset)), title_hint="后续天")
        # return mape


if __name__ == '__main__':
    my_train = train()
    config = cfg

    # config['load_path'] = "./log/last_" + str(70000) + ".pth"
    # config['load_path'] = "./log/iTmodel_UNet.pth"
    # config['load_path'] = "./log/20EPOCH.pth"
    # config['load_path'] = "./log/iTmodel_2.pth"
    config['load_path'] = "./0.8loss1+0.2loss2k5r2l0.6(7)/iTmodel_3.pth"
    config['learning_rate'] = 4e-4
    my_train.train_one(train_label=False, config=config)



