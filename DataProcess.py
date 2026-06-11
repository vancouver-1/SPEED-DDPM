import os
import openpyxl
import numpy as np
from matplotlib import pyplot
import matplotlib as mpl
from sklearn.preprocessing import MinMaxScaler
# mpl.use("TkAgg")
import scipy.stats as stats

class data_process():
    def __init__(self,length=96):
        self.length = length

    def data_norm(self,path):
        wb = openpyxl.load_workbook(path)
        # if path=="test.xlsx":
        #     self.nf = 2
        # else:
        #     self.nf = 9
        self.nf = 1  # 仅一个机组
        sheet = wb[path[:-5]]
        max_row = sheet.max_row
        max_column = sheet.max_column

        # 1是f几，2是日期
        # 功率在最后一列
        length = self.length
        power_dict = [{} for _ in range(self.nf + 1)]  # nf是机组数
        i = 2
        while 1:
            cell_f = sheet.cell(i, 1).value
            if cell_f is None:
                break
            cell_f = int(cell_f[1])
            # 获取时间
            cell_time = sheet.cell(i, 2).value  # 可以用cell==None判断数据是否为空
            temp_y = cell_time.year
            temp_m = cell_time.month
            temp_d = cell_time.day
            date_key = (temp_y, temp_m, temp_d)
            # print(cell_time) # 已确认过全部输出均为00:00:00，说明时间没乱
            cell_time = np.array([temp_y,temp_m,temp_d]).reshape((1,3)).repeat(length,axis=0)
            features = []
            for _ in range(length):
                for j in range(3,max_column+1):
                    cell = sheet.cell(i, j).value
                    if cell!="nan":
                        features.append(float(cell))
                    else:
                        features.append(cell)
                i += 1
            features = np.array(features)
            features = np.reshape(features,(length,max_column-2))
            features = np.concatenate((cell_time,features),axis=1)

            # 要读取96个时长才存进去
            power_dict[cell_f][(temp_y, temp_m, temp_d)] = features

        # 读取均值和方差
        # for i in range(1,len(power_dict)):
        #     temp = power_dict[i]
        #     temp_power = [values for _,values in temp.items()]
        #     temp_power = np.array(temp_power)
        #     temp_power = temp_power[:,:,-1]

        # 按照f1中的key顺利，依次从f1-f9提取出对应的数据，其中跳过含有nan的数据
        dataList = []
        valid_date_keys = []  # 初始化列表
        for key in power_dict[1]:
            temp = []
            flag = 1  # 表示数据是否合理，1为合理
            for i in range(1, self.nf + 1):
                if key in power_dict[i]:
                    values = power_dict[i][key]
                    if "nan" in values[:, -1]:
                        # print(f"丢弃日期（含NaN）: {key}")
                        flag = 0
                        break
                    else:
                        temp.append(values)
                else:
                    flag = 0
                    break
            if flag:
                temp = np.array(temp, np.float32)
                dataList.append(temp)
                valid_date_keys.append(key)  # ✅ 添加这行来记录有效日期
        # 下面是归一化
        dataList = np.array(dataList,dtype=np.float32) # 维度(316, 9, 96, 14)
        print("原始数据形状:", dataList.shape)

        # 只取出早上6点到晚上6点的数据进行预测
        start = 24
        end = 24 + 48
        dataList = dataList[:, :, start:end, :]

        # 进行标准化等转换
        day,nf,step,feature = dataList.shape
        dataList = dataList.reshape((-1,feature))


        dataList[:, -1] = np.where(dataList[:, -1] < 0, 0.0, dataList[:, -1])

        # 除以最大值的方法归一化
        idMax = dataList.max(axis=0)
        print(idMax)
        dataList = dataList / idMax
        idMin = dataList.min(axis=0)
        print(idMin)



        # 标准化为正态分布，N(0,1)
        # idMean = dataList.mean(axis=0)
        # idStd = dataList.std(axis=0)
        # dataList = (dataList-idMean)/idStd
        # print(idMean[-1],idStd[-1])

        dataList = dataList.reshape((day,nf,step,feature))
        # 上面的idMax的数值是
        # [2.0230000e+03 1.2000000e+01 3.1000000e+01 1.0337453e+05 1.0585360e+02
        #  1.0000000e+00 9.7109003e+00 2.7000000e+02 3.1134451e+02 1.0105169e+03
        #  1.7922001e-01 1.3337700e+01 2.7000000e+02 3.0731001e+00]

        # sheet.close()
        wb.close()
        label = False
        # for i in range(13):
        #     r, p = stats.pearsonr(dataList[0,0,:,-1], dataList[0,0,:,i])
        #     print(r,p)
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
        self.date_keys = valid_date_keys # 保留日期索引顺序

        print("总日期数：", len(self.date_keys))

    def get_torch_data(self):

        solar = self.dataList[:,:,:,-1]
        weather = self.dataList[:,:,:,:-1]
        # weather = self.dataList
        return solar,weather


if __name__=="__main__":
    data = data_process()
    # data.data_norm("数据集.xlsx")
    data.data_norm("total.xlsx")
    solar,weather = data.get_torch_data()
    print(solar.shape,weather.shape)
    print("over")
