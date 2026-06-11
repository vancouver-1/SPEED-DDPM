import numpy as np
import random

# def myPlot(label,upper,down,name,id):
#     from matplotlib import pyplot
#     import matplotlib as mpl
#     mpl.use("TkAgg")
#     pyplot.rcParams['font.sans-serif'] = ['SimHei']
#     pyplot.rcParams['axes.unicode_minus'] = False
#     pyplot.figure(figsize=(10, 6))
#     pyplot.plot(label.reshape(-1), label="Truth value", c="BLACK")
#     pyplot.plot(upper.reshape(-1), linestyle="--", c="ORANGE", label="Top")
#     pyplot.plot(down.reshape(-1), linestyle="--", c="g", label="Bottom")
#     pyplot.legend(fontsize=16)
#     pyplot.savefig("./picture/"+ name + str(id) + ".svg", format="svg")
#     pyplot.close()


def myPlot(label, upper90, down90, upper80, down80, upper70, down70, upper60, down60, upper50, down50, name, id):
    from matplotlib import pyplot
    import matplotlib as mpl
    # mpl.use("TkAgg")
    pyplot.rcParams['font.sans-serif'] = ['SimHei']
    pyplot.rcParams['axes.unicode_minus'] = False
    pyplot.figure(figsize=(10, 6))

    # 绘制真实标签
    pyplot.plot(label.reshape(-1), label="真实值", c="BLACK")

    # 绘制不同置信区间的上下界
    # pyplot.plot(upper90.reshape(-1), linestyle="--", c="ORANGE", label="90% Upper")
    # pyplot.plot(down90.reshape(-1), linestyle="--", c="g", label="90% Lower")
    #
    # pyplot.plot(upper80.reshape(-1), linestyle="--", c="BLUE", label="80% Upper")
    # pyplot.plot(down80.reshape(-1), linestyle="--", c="r", label="80% Lower")
    #
    # pyplot.plot(upper70.reshape(-1), linestyle="--", c="purple", label="70% Upper")
    # pyplot.plot(down70.reshape(-1), linestyle="--", c="brown", label="70% Lower")
    #
    # pyplot.plot(upper60.reshape(-1), linestyle="--", c="cyan", label="60% Upper")
    # pyplot.plot(down60.reshape(-1), linestyle="--", c="magenta", label="60% Lower")

    pyplot.plot(upper90.reshape(-1), linestyle="--", c="ORANGE", label="90% 上界")
    pyplot.plot(down90.reshape(-1), linestyle="--", c="g", label="90% 下界")

    pyplot.plot(upper80.reshape(-1), linestyle="--", c="BLUE", label="80% 上界")
    pyplot.plot(down80.reshape(-1), linestyle="--", c="r", label="80% 下界")

    pyplot.plot(upper70.reshape(-1), linestyle="--", c="purple", label="70% 上界")
    pyplot.plot(down70.reshape(-1), linestyle="--", c="brown", label="70% 下界")

    pyplot.plot(upper60.reshape(-1), linestyle="--", c="cyan", label="60% 上界")
    pyplot.plot(down60.reshape(-1), linestyle="--", c="magenta", label="60% 下界")

    pyplot.plot(upper50.reshape(-1), linestyle="--", c="k", label="50% 上界")
    pyplot.plot(down50.reshape(-1), linestyle="--", c="gray", label="50% 下界")
    power_limit = [0.6545] * 16 + [0.5236] * 16 + [0.6545] * 16  # 长度为48

    # 横坐标
    x = np.arange(48)

    # 绘制分时段功率限制线（折线/阶梯线）
    pyplot.step(x, power_limit, where='mid', color='black',linestyle='--', label="功率限值")
    # 添加图例
    pyplot.legend(fontsize=15)
    # 自定义横坐标刻度（示例：从 06:00 开始每 2 小时一个刻度）
    x = np.arange(48)
    ticks = np.arange(0, 48, 8)  # 每8个点=2小时
    tick_labels = ["06:00", "08:00", "10:00", "12:00", "14:00", "16:00"]
    pyplot.xticks(ticks=ticks, labels=tick_labels, fontsize=14, rotation=0)

    # 设置纵坐标刻度字体大小、格式（两位小数，可选）
    from matplotlib.ticker import FormatStrFormatter
    ax = pyplot.gca()
    ax.tick_params(axis='y', labelsize=14)
    ax.yaxis.set_major_formatter(FormatStrFormatter('%.2f'))  # 控制y轴数字格式

    # 坐标轴名称和标题（按需修改）
    pyplot.xlabel("时间（06:00–18:00，15min间隔）", fontsize=14)
    pyplot.ylabel("功率（归一化）", fontsize=14)
    # pyplot.title("预测区间与真实值", fontsize=16)

    # 保存图像
    pyplot.savefig("./picture/" + name + str(id) + ".svg", format="svg")
    pyplot.close()

def twoPlot(label,pre,name,id):
    from matplotlib import pyplot
    import matplotlib as mpl
    mpl.use("TkAgg")
    pyplot.rcParams['font.sans-serif'] = ['SimHei']
    pyplot.rcParams['axes.unicode_minus'] = False
    pyplot.figure(figsize=(10, 6))
    pyplot.plot(label.reshape(-1), label="Truth value", c="BLACK")
    pyplot.plot(pre.reshape(-1),  c="ORANGE", label="Predict")
    pyplot.legend(fontsize=16)
    pyplot.savefig("./picture2/"+ name + str(id) + ".svg", format="svg")
    pyplot.close()


def ComputePossible(flagList,SwList,AwList,PICEList):
    # -*- coding: UTF-8 -*-
    random.seed(43)

    flagList = np.array(flagList)
    SwList = np.array(SwList)
    AwList = np.array(AwList)
    PICEList = np.array(PICEList)
    conList = []
    acc_flag = flagList.mean(axis=0)  # 每个置信度等级的平均值
    acc_Sw = SwList.mean(axis=0)
    acc_Aw = AwList.mean(axis=0)
    acc_PICE = PICEList.mean(axis=0)

    print("Sw指标:", acc_Sw.mean())
    print("Aw指标:", acc_Aw.mean())
    print("PICE指标:", acc_PICE.mean())
    print("置信度指标:", acc_flag.mean())
    # for start in range(0,9):

        # kList = [start + i * 9 for i in range(64)]
        # kList = np.array(kList)
        # kList = [k for k in kList if k < flagList.shape[0]]
        # print(f"这是第{start}组数据")
        # print("置信度概率")
        # acc_flag = flagList[kList, :].sum(axis=0) / len(kList)
        # print(acc_flag)
        # print(sum(abs(acc_flag)) / len(acc_flag))
        # conList.append(sum(abs(acc_flag)) / len(acc_flag))

    #     print("Sw指标")
    #     # acc_Sw = SwList[:, :].sum(axis=0) / len(flagList)
    #     # print(acc_Sw)
    #     # print(sum(acc_Sw) / len(acc_Sw))
    #     acc_Sw = SwList[kList, :].sum(axis=0) / len(kList)
    #     print(sum(acc_Sw) / len(acc_Sw))
    #
    #
    #     print("Aw指标")
    #     # acc_Aw = AwList[:, :].sum(axis=0) / len(flagList)
    #     # print(acc_Aw)
    #     # print(sum(acc_Aw) / len(acc_Aw))
    #     acc_Aw = AwList[kList, :].sum(axis=0) / len(kList)
    #     print(sum(acc_Aw) / len(acc_Aw))
    #
    #
    #
    # print("==========")
    # print(f"Sw 总体均值：{Sw_avg}")
    # print(f"Aw 总体均值：{Aw_avg}")
    # print("总的置信度指标：", sum(conList) / len(conList))

def ComputePoint(mape,rmse,r2,flagList):
    flagList = np.array(flagList)
    kList = [i*64 for i in range(9+1)]
    kList = [k for k in kList if k < flagList.shape[0]]
    # kList = [0, 24, 35, 61]
    # -*- coding: UTF-8 -*-
    print("加权平均绝对误差：", sum(mape) / len(mape))
    for i in range(len(kList)-1):
        temp_max = mape[kList[i]:kList[i+1]]
        s1 = sum(temp_max) / len(temp_max)
        print(str(i), "  准确率：", s1)

    print("下面是RMSE")
    print("均值：", sum(rmse) / len(rmse))
    for i in range(len(kList)-1):
        temp_max = rmse[kList[i]:kList[i+1]]
        s1 = sum(temp_max) / len(temp_max)
        print(str(i), "  准确率：", s1)

    print("下面是R^2")
    print("均值：", sum(r2) / len(r2))
    for i in range(len(kList)-1):
        temp_max = r2[kList[i]:kList[i+1]]
        s1 = sum(temp_max) / len(temp_max)
        print(str(i), "  准确率：", s1)



def ComputeError(MPICD):

    kList = [i*64 for i in range(9+1)]
    kList = [k for k in kList if k < 78]
    # kList = [0, 24, 35, 61]
    # -*- coding: UTF-8 -*-
    print("下面是区间误差")
    for i in range(len(kList)-1):
        r2 = MPICD[kList[i]:kList[i + 1],:].sum(axis=0) / (kList[i+1] - kList[i])
        print(r2)
        print(sum(r2) / len(r2))

    # for i in range(MPICD.shape[1]):
    #     print("下面是"+str((9-i)*10)+"%区间误差")
    #     r2 = MPICD[:,i]
    #     print("误差：", sum(r2) / len(r2))
    #     for i in range(3):
    #         temp_max = r2[kList[i]:kList[i + 1]]
    #         s1 = sum(temp_max) / len(temp_max)
    #         print(str(i), "  误差：", s1)

import torch
from torch import nn
def smart_optimizer(model, name="Adam", lr=0.001, momentum=0.9, decay=5e-3):
    """
    Initializes YOLOv5 smart optimizer with 3 parameter groups for different decay configurations.
    Groups are 0) weights with decay, 1) weights no decay, 2) biases no decay.
    """
    g = [], [], []  # optimizer parameter groups
    bn = tuple(v for k, v in nn.__dict__.items() if "Norm" in k)  # normalization layers, i.e. BatchNorm2d()
    for v in model.modules():
        for p_name, p in v.named_parameters(recurse=0):
            if p_name == "bias":  # bias (no decay)
                g[2].append(p)
            elif p_name == "weight" and isinstance(v, bn):  # weight (no decay)
                g[1].append(p)
            else:
                g[0].append(p)  # weight (with decay)

    if name == "Adam":
        optimizer = torch.optim.Adam(g[2], lr=lr, betas=(momentum, 0.999))  # adjust beta1 to momentum
    elif name == "AdamW":
        optimizer = torch.optim.AdamW(g[2], lr=lr, betas=(momentum, 0.999), weight_decay=0.0)
    elif name == "RMSProp":
        optimizer = torch.optim.RMSprop(g[2], lr=lr, momentum=momentum)
    elif name == "SGD":
        optimizer = torch.optim.SGD(g[2], lr=lr, momentum=momentum, nesterov=True)
    else:
        raise NotImplementedError(f"Optimizer {name} not implemented.")

    optimizer.add_param_group({"params": g[0], "weight_decay": decay})  # add g0 with weight_decay
    optimizer.add_param_group({"params": g[1], "weight_decay": 0.0})  # add g1 (BatchNorm2d weights)
    return optimizer

