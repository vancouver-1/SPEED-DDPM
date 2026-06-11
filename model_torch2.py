import time
import torch
import torch.nn as nn
import torchvision.models._utils as _utils
import torchvision.models as models
import torch.nn.functional as F



class LSTM_model(nn.Module):
    def __init__(self):
        super(LSTM_model, self).__init__()

        cell = 256
        self.LSTM = nn.LSTM(34,cell,batch_first=True,num_layers=2,bidirectional=False)
        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LayerNorm([32]),
            nn.ReLU())
        # self.att = selfAttention(cell)
        # self.att2 = selfAttention(cell)
        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            nn.LayerNorm([96]),
            # nn.BatchNorm1d(cell),
            nn.ReLU())
        self.img = nn.Sequential(
            nn.Linear(3, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.LSTM(32, 96, batch_first=True, num_layers=2, bidirectional=False)
        )

        self.out = nn.Linear(cell, 96)

    def forward(self,power,weather,img):

        x2 = self.weather(weather[:,-2:,:].reshape((weather.shape[0],-1))).unsqueeze(2)
        x = self.input(power)
        img, _ = self.img(img[:, :, :])
        img = img[:,-1,:].unsqueeze(2)
        y = torch.cat([x,x2,img],dim=-1)
        x3,_ = self.LSTM(y)
        out = self.out(x3[:,-1,:])

        return out.unsqueeze(2)

class AttLSTM(nn.Module):
    def __init__(self):
        super(AttLSTM, self).__init__()

        cell = 256
        self.LSTM = nn.LSTM(34,cell,batch_first=True,num_layers=2,bidirectional=False)
        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LayerNorm([32]),
            nn.ReLU())

        # self.att2 = selfAttention(cell)
        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            nn.LayerNorm([96]),
            # nn.BatchNorm1d(cell),
            nn.ReLU())
        self.img = nn.Sequential(
            nn.Linear(3, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.LSTM(32, 96, batch_first=True, num_layers=2, bidirectional=False)
        )
        self.att = selfAttention(96)
        self.out = nn.Linear(cell, 96)
        self.attention = nn.Linear(cell, 1)


    def forward(self,power,weather,img):
        x2 = self.weather(weather[:,-2:,:].reshape((weather.shape[0],-1))).unsqueeze(2)
        # x,_ = self.att(power.squeeze(2))
        # att = x.unsqueeze(2)
        x = self.input(power)
        img, _ = self.img(img[:, :, :])
        img = img[:,-1,:].unsqueeze(2)
        y = torch.cat([x,x2,img],dim=-1)
        x3,_ = self.LSTM(y)

        attention_weights = F.softmax(self.attention(x3), dim=1)
        attended_output = torch.sum(x3 * attention_weights, dim=1)
        out = self.out(attended_output+x3[:,-1,:])
        return out.unsqueeze(2)


class CnnLSTM(nn.Module):
    def __init__(self):
        super(CnnLSTM, self).__init__()
        cell = 60

        self.input = nn.Sequential(
            nn.Linear(64, 96),
            nn.LayerNorm([96]),
            nn.ReLU(),
        )

        self.CNN = nn.Sequential(
            nn.Conv1d(96, cell,3,padding="same"),
        )

        self.img = nn.Sequential(
            nn.Linear(3, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.LSTM(32, 96, batch_first=True, num_layers=2, bidirectional=False)
        )

        self.outCNN = nn.Sequential(
            nn.Linear(cell * 2, 96),
        )
        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            nn.LayerNorm([96]),
            # nn.BatchNorm1d(cell),
            nn.ReLU())
        self.out = nn.Linear(cell*3, 96)

    def forward(self,power,weather,img):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        img, _ = self.img(img[:, :, :])
        img = img[:, -1, :].unsqueeze(2)
        x = power
        y = torch.cat([x,weather,img],dim=-1)
        y= self.CNN(y)
        y = self.out(y.reshape((y.shape[0],-1))).unsqueeze(2)
        # y,_ = self.LSTM(y)
        # y = y[:,-1,:].unsqueeze(2)
        return y

class iTModel(nn.Module):
    def __init__(self):
        super(iTModel, self).__init__()
        from iTransformer import Model as iTrans
        from config import args

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.LSTM(32, 96, batch_first=True, num_layers=2, bidirectional=False))

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            nn.LayerNorm([96]),
            # nn.BatchNorm1d(cell),
            nn.ReLU())

        self.img = nn.Sequential(
            # nn.Linear(3, 32),
            # nn.LayerNorm([32]),
            # nn.ReLU(),
            nn.LSTM(3, 96, batch_first=True, num_layers=2, bidirectional=False)
        )

        args.e_layers = 1
        self.model = iTrans(args)

    def forward(self,xt,weather,img):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        img, _ = self.img(img[:, :, :])
        img = img[:, -1, :].unsqueeze(2)
        t = torch.cat([weather,img],dim=-1)

        out = self.model(xt, t)
        return out

class selfAttention(nn.Module):
    def __init__(self,cell):
        super(selfAttention, self).__init__()
        embed_dim = cell
        num_heads = 8
        self.fc1 = nn.Sequential(
            nn.Linear(cell, cell),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell]),
            nn.ReLU(),
            )
        self.fc2 = nn.Sequential(
            nn.Linear(cell, cell),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell]),
            nn.ReLU(),
            )
        self.fc3 = nn.Sequential(
            nn.Linear(cell, cell),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell]),
            nn.ReLU(),
            )
        self.att = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True,dropout=0.1)

    def forward(self,x):
        x1 = self.fc1(x)
        x2 = self.fc2(x)
        x3 = self.fc3(x)
        x = self.att(x1,x2,x3)
        return x






if __name__ == '__main__':
    # model=mobile_pfn(cfg_mnet)
    import numpy as np
    # model = MobileNetV1()
    # model=mobile_pfn(cfg_mnet)
    num_class = 3
    num_segments = 6

    # model = LSTM_model()
    model = AttLSTM()
    # model = CnnLSTM()
    model.eval()
    # model.cuda()
    model.to("cpu")
    import time
    import numpy as np

    input1 = np.random.random(size=(8,96,1))
    input1 = np.array(input1, dtype=np.float32)
    input1 = torch.from_numpy(input1).cpu()

    input2 = np.random.random(size=(8, 12, 10))
    input2 = np.array(input2, dtype=np.float32)
    input2 = torch.from_numpy(input2).cpu()

    input3 = np.random.random(size=(8, 12,3))
    input3 = np.array(input3, dtype=np.float32)
    input3 = torch.from_numpy(input3).cpu()


    start = time.time()
    for i in range(200):
        output = model(input1,input2,input3)

    # output=model(torch.from_numpy(input).to("cuda:0"))
    end = time.time()
    # print(output)
    print("所需要的时间：", round((end - start) / 200, 4))


