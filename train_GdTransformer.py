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
from sklearn.metrics import mean_squared_error, r2_score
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

        model = GdTransformer()
        model.to(device)

        load_path = self.config['load_path']
        epo_start = 0
        tag = 0
        if tag:
            model = torch.load("./log/GdTransformer_best.pth")
            print("加载模型成功")


        optimizer = torch.optim.AdamW(model.parameters(), lr=self.config['learning_rate'],weight_decay=0.2)
        # optimizer = torch.optim.Adam(model.parameters(), lr=self.config['learning_rate'])
        MLoss = MleLoss(reduction="mean")

        # criterion = nn.MSELoss()
        epoch = self.config['epoch']

        # dataset = new_face_dataset("mobile_train.txt")  # Dataset部分自定义过的face_dataset
        dataset = clip_dataset("train", self.config,dp)
        dataloader_train = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=True,
                                                       num_workers=0)
        dataset = clip_dataset("val", self.config, dp)
        dataloader_val = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False,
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
            best_epoch = 0  # 记录最佳 epoch
            for epo in range(epo_start + 1, epoch):
                # print("这是第"+str(epo)+"次训练")

                model.train()
                loss_all = 0

                bar_train = tqdm(dataloader_train, colour="GREEN", ncols=100, file=sys.stdout)
                for index, (solar,feature) in enumerate(bar_train):
                    label = solar.transpose(1, 2).to(device)
                    # print('label', label.shape)
                    # feature.shape=[b, 2, 96, 13]
                    key_data = feature.permute(0, 2, 3, 1).to(device)
                    # print('key_data',key_data.shape)
                    b, t, _, _ = key_data.shape
                    key_data = key_data.reshape((b, t, -1))
                    # print('key_data', key_data.shape)
                    optimizer.zero_grad()

                    output = model(key_data)

                    loss = MLoss(output,label)

                    loss.backward()
                    optimizer.step()

                    loss_all += loss
                    bar_train.set_postfix({"epoch":str(epo),
                                           "train_loss": round(loss.item(), 4)})
                    bar_train.update(1)

                if epo % 5 == 0:
                    val_loss_all = 0
                    bar_val = tqdm(dataloader_val, colour="CYAN", ncols=100, file=sys.stdout)
                    for index, (solar, feature) in enumerate(bar_val):
                        label = solar.transpose(1, 2).to(device)
                        key_data = feature.permute(0, 2, 3, 1).to(device)
                        b, t, _, _ = key_data.shape
                        key_data = key_data.reshape((b, t, -1))

                        output = model(key_data)
                        loss = MLoss(output, label)

                        val_loss_all += loss.item()
                        bar_val.set_postfix({"val_loss": round(loss.item(), 4)})
                        bar_val.update(1)

                    val_loss_avg = val_loss_all / len(dataloader_val)

                    # 以验证集最优保存模型
                    if grade > val_loss_avg:
                        grade = val_loss_avg
                        best_epoch = str(epo)  # 更新最佳 epoch
                        torch.save(model, log_path + "/GdTransformer.pth")
                    # with torch.no_grad():
                    #     model.eval()
                    #     bar_test = tqdm(dataloader_test, colour="YELLOW", ncols=100, file=sys.stdout)
                    #     for index, (solar,feature) in enumerate(bar_test):
                    #         label = solar.transpose(1, 2).to(device)
                    #         key_data = feature.permute(0, 2, 3, 1).to(device)
                    #         b, t, _, _ = key_data.shape
                    #         key_data = key_data.reshape((b, t, -1))
                    #
                    #
                    #         output = model(key_data)
                    #
                    #         loss = MLoss(output, label)
                    #
                    #         bar_test.set_postfix({"loss": round(loss.item(), 4)})
                    #         bar_test.update(1)
                    #         if grade > loss.item():
                    #             grade = loss.item()
                    #             torch.save(model, log_path + "/GdTransformer.pth")
        # torch.save(model, log_path + "/GdTransformer.pth")
        print("损失值：",best_epoch,grade)


    def test(self):
        set_seed(43)
        dp = data_process()
        dp.data_norm(cfg["name"])
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(device)
        model = GdTransformer()
        model.to(device)
        tag = 1
        if tag:
            model = torch.load("./log/GdTransformer3.pth")
            print("加载模型成功")

        dataset = clip_dataset("test", self.config,dp)
        dataloader_test = torch.utils.data.DataLoader(dataset, batch_size=self.config['batch_size'], shuffle=False,
                                                      num_workers=0)
        from scipy import stats
        # xList = np.linspace(0.0, 1.0, num=2002*2)
        downRate = np.array([0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45])
        upperRate = 1 - downRate

        flagList = []
        SwList = []
        AwList = []
        mae_list = []
        rmse_list =[]
        r2_list=[]
        picp_list = []
        # f = open("./log/log_id.txt", "r")
        # idList = f.read().splitlines()
        # idList = [int(x) for x in idList]

        with (torch.no_grad()):
            model.eval()
            count = 0
            total_cover = [0 for _ in range(9)]
            total_total = [0 for _ in range(9)]
            total_aw = [0.0 for _ in range(9)]
            for index, (solar,feature) in enumerate(dataloader_test):
                label = solar.transpose(1, 2).to(device)
                key_data = feature.permute(0, 2, 3, 1).to(device)
                b, t, _, _ = key_data.shape
                key_data = key_data.reshape((b, t, -1))

                output = model(key_data)

                start = time.time()

                end = time.time()
                print("使用时间1：", (end - start))


                index_m = torch.Tensor([i * 2 for i in range(output.shape[2] // 2)]).long()
                index_v = torch.Tensor([i * 2 + 1 for i in range(output.shape[2] // 2)]).long()
                a = np.array(np.array(output[:,:,index_m].cpu()))
                b = np.array(np.array(output[:,:,index_v].cpu()))
                k = stats.norm(loc=a, scale=b)

                # 提取中位预测值作为点预测
                # pred = torch.Tensor(k.ppf(0.5)).to(device)  # shape: (batch, seq_len, feature_dim)
                # 取均值作为点预测结果
                pred = torch.Tensor(a).to(device)  # shape: (batch, seq_len, feature_dim)

                # q = torch.ones(size=(power.shape[0], 1), device=device)
                outputList = []
                for i in range(1, 20, 1):
                    outputList.append(k.ppf(i*0.05))

                # 平滑曲线操作
                filter = 0
                if filter:
                    for i in range(1,94,1):
                        output[:,i,:] = (output[:,i,:]+output[:,i-1,:]+output[:,i+1,:])/3
                # outputList = [output[:, :].cpu() for i in range(19)]

                end = time.time()
                print("使用时间2：", (end - start))
                # exit(0)

                rate = [0.000]*9
                # rate[0] = -0.01
                length = t
                for j in range(solar.shape[0]):
                    x = pred[j].cpu().numpy()  # 预测值，转为 numpy 数组
                    y = label[j].cpu().numpy()  # 真实值，转为 numpy 数组

                    mae_sample = np.mean(np.abs(x - y))
                    rmse_sample = np.sqrt(mean_squared_error(y.flatten(), x.flatten()))
                    r2_sample = r2_score(y.flatten(), x.flatten())
                    mae_list.append(mae_sample)
                    rmse_list.append(rmse_sample)
                    r2_list.append(r2_sample)
                    print(f"{count} MAE: {mae_sample:.4f}, RMSE: {rmse_sample:.4f}, R²: {r2_sample:.4f}")
                    for m in range(1):

                        tempLabel = label[j, : , m].cpu()
                        flag = []
                        Sw = []
                        Aw = []
                        for i in range(9):
                            upper = torch.Tensor(outputList[-i - 1])[:,:,m]
                            down = torch.Tensor(outputList[i])[:,:,m]

                            # #-------------------------------
                            # # 把90%的保存一下，做数据
                            # save_flag = 0
                            # if save_flag:
                            #     save_id = 13
                            #     save_upper = upper[save_id,:]
                            #     save_down = down[save_id,:]
                            #     inverse_norm = 13.6
                            #     qList = []
                            #     temp = np.array(save_upper) * inverse_norm
                            #     qList.append(temp)
                            #     temp = np.array(save_down) * inverse_norm
                            #     qList.append(temp)
                            #     qList = np.array(qList)
                            #     np.savetxt('./data/数据GdTransformer_' + str(save_id) + '.csv', qList, delimiter=',')
                            #     exit(0)
                            # # -------------------------------

                            tempUpper = upper[j,:] *(1-rate[i])
                            tempDown = down[j,:]*(1+rate[i])

                            # 异常值置为0
                            # iszero = tempLabel == 0
                            # tempUpper[iszero] = 0
                            # tempDown[iszero] = 0
                            under_zero = tempDown<0
                            tempDown[under_zero] = 0

                            f1 = tempUpper >= tempLabel
                            f2 = tempDown <= tempLabel
                            pos = sum(f1*f2)
                            neg = length - pos
                            flag_temp = (pos * (1 - (1 - (i + 1) * 0.1)) + neg * (0 - (1 - (i + 1) * 0.1))).item()

                            Sw_temp = (tempUpper - tempDown) + 1 / downRate[i] * (
                                    tempDown - tempLabel) * (~f2) + 1 / downRate[i] * (tempLabel - tempUpper) * (~f1)
                            Aw_temp = tempUpper - tempDown

                            # PICP统计
                            cover = (tempLabel >= tempDown) & (tempLabel <= tempUpper)
                            total_cover[i] += cover.sum().item()
                            total_total[i] += tempLabel.shape[0]

                            # AW统计
                            total_aw[i] += Aw_temp.mean().item()
                            flag.append(round(flag_temp/ length,4))
                            Sw.append(Sw_temp.sum())
                            Aw.append(Aw_temp.mean())
                            save_flag = 0

                            flagList.append(flag)
                            SwList.append(Sw)
                            AwList.append(Aw)


                            if i==0:
                                # start_plot = 25
                                # end_plot = 70
                                # start_plot = 12
                                # end_plot = 35
                                start_plot = 0
                                end_plot = 48

                                # myPlot(tempLabel.reshape(-1)[start_plot:end_plot],
                                #        tempUpper.reshape(-1)[start_plot:end_plot],
                                #        tempDown.reshape(-1)[start_plot:end_plot],"GdTransformer",count) # str(m)+
                                count += 1

                print("\n=== 各置信区间 PICP 与 AW ===")

                for i in range(9):
                    q_low = round((i + 1) * 0.05, 2)
                    q_up = round(1 - q_low, 2)
                    picp = total_cover[i] / total_total[i] if total_total[i] > 0 else 0
                    aw_avg = total_aw[i] / count if count > 0 else 0
                    print(f"区间 [{q_low:.2f}, {q_up:.2f}] -> PICP: {picp:.4f}, AW: {aw_avg:.4f}")
                    picp_list.append(picp)

                avg_picp = sum(picp_list) / len(picp_list) if len(picp_list) > 0 else 0
                print(f"\n平均 PICP：{avg_picp:.4f}")


        mean_mae = sum(mae_list) / len(mae_list)
        mean_rmse = sum(rmse_list) / len(rmse_list)
        mean_r2 = sum(r2_list) / len(r2_list)


        PICEList = []
        ComputePossible(flagList,SwList,AwList,PICEList)
        print(f"\n平均 MAE: {mean_mae:.4f} 平均 rmse {mean_rmse:.4f} 平均 r2 {mean_r2:.4f}")
        # ComputePoint(mape, flagList)


if __name__ == '__main__':
    my_train = train()
    # my_train.train_one(train_label=True)
    my_train.test()

