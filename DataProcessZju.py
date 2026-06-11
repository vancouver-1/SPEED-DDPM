import os
import openpyxl
import numpy as np
from matplotlib import pyplot
import matplotlib as mpl
from sklearn.preprocessing import MinMaxScaler
# mpl.use("TkAgg")
import scipy.stats as stats

class data_process():
    def __init__(self,length=48):
        self.length = length

    def data_norm(self,path=None):
        path = "ZjuData/"
        dataPath = os.listdir(path)

        dataList = []
        choice = np.array([0, 1, 2, 3, 4, 5, 18])
        for i in range(len(dataPath)):
            name = dataPath[i]
            if name[-3:] != "csv":
                continue
            f = np.loadtxt(path + name, str, delimiter=",", skiprows=1)

            length = int(f.shape[0] / self.length)
            f = f[...,choice]
            f = np.array(f, dtype=np.float32)

            # MaxPower = np.max(f[:,-1])
            # f[:,-1] = f[:,-1]/MaxPower

            f = f.reshape((length,self.length,-1))
            dataList.append(f)


        dataList = np.array(dataList)
        dataList = dataList.transpose((1,0,2,3))

        day, nf, step, feature = dataList.shape
        dataList = dataList.reshape((-1, feature))
        idMax = dataList.max(axis=0)
        dataList = dataList / idMax
        dataList[:, -1] = np.where(dataList[:, -1] < 0, 0.0, dataList[:, -1])

        dataList = dataList.reshape((day, nf, step, feature))

        # for i in range(13):
        #     r, p = stats.pearsonr(dataList[0,0,:,-1], dataList[0,0,:,i])
        #     print(r,p)
        label = False
        if label==True:
            pyplot.rcParams['font.sans-serif'] = ['SimHei']
            pyplot.rcParams['axes.unicode_minus'] = False
            for m in range(20):
                pyplot.figure(figsize=(10, 6))
                # pyplot.title("{}".format(1))
                for i in range(dataList.shape[1]):
                    pyplot.plot(dataList[m,i,:,-1])
                # pyplot.legend()
                pyplot.xticks(np.arange(0, 96, 16), fontsize=16)
                pyplot.yticks(fontsize=16)
                pyplot.xlabel("时间点/15min", fontsize=16)
                pyplot.ylabel("功率/kw", fontsize=16)
                pyplot.savefig("测试/test"+str(m)+".svg", format="svg")
                pyplot.close()
            for m in range(20):
                pyplot.figure(figsize=(10, 6))
                # pyplot.title("{}".format(1))
                for i in range(dataList.shape[1]):
                    pyplot.plot(dataList[m,i,:,-9])
                # pyplot.legend()
                pyplot.xticks(np.arange(0, 96, 16), fontsize=16)
                pyplot.yticks(fontsize=16)
                pyplot.xlabel("时间点/15min", fontsize=16)
                pyplot.ylabel("功率/kw", fontsize=16)
                pyplot.savefig("测试/test"+str(m)+"_r.svg", format="svg")
                pyplot.close()

        # dataList = dataList.reshape((dataList.shape[0], dataList.shape[1], dataList.shape[2] // 2, 2, dataList.shape[3]))
        # dataList = dataList.mean(axis=3)
        self.dataList = dataList



    def get_torch_data(self):
        solar = self.dataList[:,:,:,-1]
        weather = self.dataList[:,:,:,:-1]

        return solar,weather


if __name__=="__main__":
    data = data_process()
    # data.data_norm("数据集.xlsx")
    data.data_norm("test.xlsx")
    solar,weather = data.get_torch_data()
    print(solar.shape,weather.shape)
    print("over")



