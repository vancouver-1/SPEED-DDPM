import random
from torch.utils import data
import torch
import numpy as np
from config import *
import os
from DataProcess import data_process
# from DataProcessZju import data_process

class clip_dataset(data.Dataset):

    # def __init__(self, flag, cfg, dp):
    #     self.config = cfg
    #     solar, weather = dp.get_torch_data()
    #
    #     random.seed(43)  # 固定随机种子
    #
    #     # 计算总数据集的长度
    #     total_length = solar.shape[0]
    #     # 选取特征
    #     choice_feature = np.array([3, 6, 7, 8, 10])
    #     weather = weather[:, :, :, choice_feature]
    #     # 索引保存路径
    #     split_dir = os.path.join("dataset_splits")
    #     os.makedirs(split_dir, exist_ok=True)
    #     train_idx_path = os.path.join(split_dir, "train_indices.npy")
    #     test_idx_path = os.path.join(split_dir, "test_indices.npy")
    #
    #     # 若文件存在，则直接读取划分索引；否则生成并保存
    #     if os.path.exists(train_idx_path) and os.path.exists(test_idx_path):
    #         print("加载已有的数据划分索引...")
    #         train_indices = np.load(train_idx_path)
    #         test_indices = np.load(test_idx_path)
    #     else:
    #         print("首次划分数据，保存索引...")
    #         sampled_indices = random.sample(range(total_length), int(total_length * 0.8))
    #         remaining_indices = list(set(range(total_length)) - set(sampled_indices))
    #
    #         sorted_indices = np.argsort(sampled_indices)
    #         train_indices = np.array(sampled_indices)[sorted_indices]
    #         test_indices = np.array(remaining_indices)
    #
    #         # 保存索引文件
    #         np.save(train_idx_path, train_indices)
    #         np.save(test_idx_path, test_indices)

        # print(f"测试集包含的日期（共 {len(test_indices)} 天）：")
        # for idx in sorted(test_indices):
        #     y, m, d = dp.date_keys[idx]  # dp.date_keys 即在 data_norm 中保存的有效日期列表
        #     print(f"{y:04d}-{m:02d}-{d:02d}")

        # if flag == "train":
        #     self.solar = solar[train_indices, :]
        #     self.weather = weather[train_indices, :]
        # else:
        #     self.solar = solar[test_indices, :]
        #     self.weather = weather[test_indices, :]


        # 计算每个特征的均值和标准差
        # self.mv = []
        # for i in range(self.solar.shape[1]):
        #     temp = self.solar[:, i]
        #     self.mv.append([temp.mean(), temp.std()])
        #     print(i, self.mv[i])
        #
        # if True in np.isnan(self.solar):
        #     print("Debug: Solar data contains NaN values")
        # if True in np.isnan(self.weather):
        #     print("Debug: Weather data contains NaN values")
    def __init__(self, flag, cfg, dp):
        self.config = cfg
        solar, weather = dp.get_torch_data()
        random.seed(43)

        # 选定特征
        choice_feature = np.array([3, 4, 5, 6 , 7,  8, 10])
        # choice_feature = np.array([3, 6, 7, 8, 10])#5特征
        # choice_feature = np.array([3, 4, 5, 6, 8, 10])#6特征
        weather = weather[:, :, :, choice_feature]

        total_len = solar.shape[0]
        train_len = int(total_len * 0.8)
        val_len = int(total_len * 0.1)
        test_len = total_len - train_len - val_len  # 剩余作为测试集

        if flag == "train":
            self.solar = solar[:train_len, :]
            self.weather = weather[:train_len, :]
        elif flag == "val":
            self.solar = solar[train_len:train_len + val_len, :]
            self.weather = weather[train_len:train_len + val_len, :]
        elif flag == "test":
            self.solar = solar[train_len + val_len:, :]
            self.weather = weather[train_len + val_len:, :]
            remove_days = [2, 8, 12, 24, 27, 28, 32]  # 举例
            # remove_days = [2,3,6,7,9,12,17,22,24,28,32]
            # 生成保留的索引
            total_test_days = self.solar.shape[0]
            keep_indices = [i for i in range(total_test_days) if i not in remove_days]

            # 筛选出保留的样本
            self.solar = self.solar[keep_indices, :]
            self.weather = self.weather[keep_indices, :]
        else:
            raise ValueError(f"Unknown flag: {flag}. Use 'train', 'val', or 'test'.")
    #
        self.mv = []
        for i in range(self.solar.shape[1]):
            temp = self.solar[:, i, :]
            self.mv.append([temp.mean(), temp.std()])
            print(i, self.mv[i])

        if True in np.isnan(self.solar):
            print("Debug:功率数据异常")
        if True in np.isnan(self.weather):
            print("Debug:天气数据异常")
    # def __init__(self,flag,cfg,dp):
    #     self.config=cfg
    #     solar, weather = dp.get_torch_data()
    #     random.seed(43)
    #
    #     # 随机打乱
    #     # shuffle = [i for i in range(solar.shape[0])]
    #     # random.shuffle(shuffle)
    #     # solar = solar[np.array(shuffle),:]
    #     # weather = weather[np.array((shuffle)),:]
    #
    #     # rate = 1/3
    #     rate = 0.8
    #     length = int(solar.shape[0] * rate)
    #
    #     choice_feature = np.array([3,6,7,8,10])
    #     # choice_feature = np.array([8, 9])
    #     weather = weather[:,:,:,choice_feature]
    #
    #
    #     if flag=="train":
    #         self.solar,self.weather = solar[:length,:],weather[:length,:]
    #     else:
    #         self.solar,self.weather = solar[length:,:],weather[length:,:]
    #
    #     self.mv = []
    #     for i in range(self.solar.shape[1]):
    #         temp = self.solar[:, i, :]
    #         self.mv.append([temp.mean(), temp.std()])
    #         print(i, self.mv[i])
    #
    #
    #     if True in np.isnan(self.solar):
    #         print("Debug:功率数据异常")
    #     if True in np.isnan(self.weather):
    #         print("Debug:天气数据异常")

    def __getitem__(self,index):
        solar = self.solar[index,:]
        weather = self.weather[index,:]
        feature = weather
        # temp = []
        # year = weather[0,0]
        # month = weather[0,1]
        # day = weather[0,2]
        # temp.append(year)
        # temp.append(month)
        # temp.append(day)
        # for i in range(3,weather.shape[1]):
        #     x1 = np.max(weather[:,i])
        #     x2 = np.min(weather[:, i])
        #     x3 = np.mean(weather[:, i])
        #     temp.append(x1)
        #     temp.append(x2)
        #     temp.append(x3)
        # feature = np.array(temp,dtype=np.float32)

        return solar,feature

    def __len__(self):
        return self.solar.shape[0]


if __name__ == '__main__':
    # 创建Dateset(可以自定义)
    dp = data_process()
    dp.data_norm(cfg["name"])
    # dp.data_norm("test.xlsx")
    dataset = clip_dataset("train",cfg,dp)

    # Dataset传递给DataLoader
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=256, shuffle=True, num_workers=0)
    # DataLoader迭代产生训练数据提供给模型
    epoch=1
    mape = []
    for i in range(epoch):
        for index, (solar,feature) in enumerate(dataloader):
            print(solar.shape,feature.shape)

    # print("准确率：",sum(mape)/len(mape))

