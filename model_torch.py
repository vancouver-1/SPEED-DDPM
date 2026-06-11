import time
import torch
import torch.nn as nn
import torchvision.models._utils as _utils
import torchvision.models as models
import torch.nn.functional as F



def conv_bn(inp, oup, stride = 1, leaky = 0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 2, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        # nn.GroupNorm(int(oup/4),oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

def conv_bn_no_relu(inp, oup, stride):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 2, stride, 1, bias=False),
        nn.BatchNorm2d(oup),
        # nn.GroupNorm(int(oup / 4), oup),
    )

def conv_bn1X1(inp, oup, stride, leaky=0):
    return nn.Sequential(
        nn.Conv2d(inp, oup, 1, stride, padding=0, bias=False),
        nn.BatchNorm2d(oup),
        # nn.GroupNorm(int(oup / 4), oup),
        nn.LeakyReLU(negative_slope=leaky, inplace=True)
    )

def conv_dw(inp, oup, stride, leaky=0.1):
    return nn.Sequential(
        nn.Conv2d(inp, inp, 2, stride, 1, groups=inp, bias=False),
        nn.BatchNorm2d(inp),
        # nn.GroupNorm(int(oup / 4), inp),
        nn.LeakyReLU(negative_slope= leaky,inplace=True),
        nn.Conv2d(inp, oup, 1, 1, 0, bias=False),
        nn.BatchNorm2d(oup),
        # nn.GroupNorm(int(oup / 4), oup),
        nn.LeakyReLU(negative_slope= leaky,inplace=True),
    )




class MobileNetV1(nn.Module):
    def __init__(self):
        super(MobileNetV1, self).__init__()
        self.stage1 = nn.Sequential(
            conv_bn(1, 8, 1, leaky = 0.1),    # 3
            conv_dw(8, 16, 1),   # 7
        )
        self.stage2 = nn.Sequential(
            conv_dw(16, 32, 1),  # 43 + 16 = 59

        )
        self.stage3 = nn.Sequential(
            conv_dw(32, 64, 1), # 219 +3 2 = 241
            conv_dw(64, 256, 1), # 241 + 64 = 301
        )

        self.avg = nn.AdaptiveAvgPool2d((1,1))
        # self.fc_new = nn.Linear(256, 8)

    def forward(self, x):
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        # x = self.FPN(x)
        x = self.avg(x)
        # # x = self.model(x)
        x = x.view(-1, 256)
        # x = self.fc_new(x)
        return x



class CnnPower(nn.Module):
    def __init__(self):
        super(CnnPower, self).__init__()
        self.cnn1 = MobileNetV1()
        self.cnn2 = MobileNetV1()
        # self.cnn2 = nn.Linear(30*5,256)
        self.fc = nn.Linear(96, 256)
        embed_dim = 256
        num_heads = 8
        self.att = nn.MultiheadAttention(embed_dim, num_heads,batch_first=True)
        self.out = nn.Linear(256,3)
        self.fc2 = nn.Linear(256*3,96)


    def forward(self,power,img,weather):
        x1 = self.cnn1(img.unsqueeze(1))
        x2 = self.cnn1(weather)
        # x2 = self.cnn2(weather.reshape((x1.shape[0],-1)))
        # x2 = x1
        x3 = self.fc(power.reshape((-1,96)))
        attn_output, attn_output_weights = self.att(x1, x2, x3)
        out = self.out(attn_output)

        # x = torch.cat((x1,x2,x3),dim=1)
        # out = self.fc2(x).unsqueeze(2)
        return out


class CNN_model(nn.Module):
    def __init__(self):
        super(CNN_model, self).__init__()
        self.cnn1 = MobileNetV1()
        self.cnn2 = MobileNetV1()
        # self.cnn2 = nn.Linear(30*5,256)
        self.fc = nn.Linear(96, 256)
        embed_dim = 256
        num_heads = 8
        self.att = nn.MultiheadAttention(embed_dim, num_heads,batch_first=True)

        self.fc2 = nn.Linear(96,150)
        self.fc3 = nn.Linear(96, 512)

        cell = 256
        self.LSTM1 = nn.LSTM(1,cell,batch_first=True,num_layers=3)


        self.out = nn.Sequential(
            nn.Linear(256*3, 1024),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.LayerNorm([256]),
        )
        self.out3 = nn.Linear(256, 3)

        self.out96 = nn.Linear(256, 96)


    def forward(self,power,img,weather):
        x1 = self.cnn1(img.unsqueeze(1))
        x2 = self.cnn2(weather.unsqueeze(1))
        x3,_ = self.LSTM1(power)
        # y = torch.cat([x2,x3[:,-1,:]],dim=-1)
        y = torch.cat([x1, x2,x3[:,-1,:]], dim=-1)
        # out = self.out(x3[:,-1,:])
        out = self.out(y)
        out3 = self.out3(out)
        out96 = self.out96(out)

        return out3,out96


class LSTM_model(nn.Module):
    def __init__(self):
        super(LSTM_model, self).__init__()

        cell = 512
        self.LSTM1 = nn.LSTM(32,cell,batch_first=True,num_layers=2,bidirectional=False)

        self.out1 =nn.Sequential(
            nn.Linear(cell, 1024),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            nn.Linear(1024, 256),
            nn.LayerNorm([256]),
        )
        self.out3 = nn.Linear(256 + 96, 3)

        self.out96 = nn.Linear(256, 96)


        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LayerNorm([32]),
            nn.ReLU())
        self.att = selfAttention(cell)
        self.att2 = selfAttention(cell)
        self.weather = nn.Sequential(
            nn.Linear(10 * 2, cell),
            nn.LayerNorm([cell]),
            # nn.BatchNorm1d(cell),
            nn.ReLU())
        self.norm = nn.LayerNorm([256+96])
        # self.norm = nn.BatchNorm1d(256 + 96)

    def forward(self,power,weather):

        x2 = self.weather(weather[:,-2:,:].reshape((weather.shape[0],-1)))
        x = self.input(power) #精度在2.4%

        x3,_ = self.LSTM1(x)
        # y = torch.cat([x2,x3[:,-1,:]],dim=-1)
        # y = torch.cat([x1, x1], dim=-1)

        # x = x3[:,-1,:]
        # x3,_ = self.att(x,x,x)
        x3_att,_ = self.att(x3[:,-1,:])

        # x3 = x3[:,-1,:].reshape((x3.shape[0], -1))
        out = self.out1(x3[:,-1,:] + x2 + x3_att)


        out96 = self.out96(out)

        out = torch.cat([out,out96],dim=-1)
        out = self.norm(out)

        out3 = self.out3(out)

        # out = self.out(y)

        return out3 , out96

from model_torch2 import *

class LSTM_model2(nn.Module):
    def __init__(self):
        super(LSTM_model2, self).__init__()

        cell = 512
        self.LSTM1 = nn.LSTM(32,cell,batch_first=True,num_layers=2,bidirectional=False)

        self.img = nn.Sequential(
            nn.Linear(3, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False)
        )

        self.out1 =nn.Sequential(
            nn.Linear(cell, 1024),
            # nn.BatchNorm1d(1024),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            nn.Linear(1024, 256),
            # nn.BatchNorm1d(256),
            nn.LayerNorm([256]),
        )
        self.out3 = nn.Linear(256 + 96, 3)

        self.out96 = nn.Linear(256, 96)


        self.input = nn.Sequential(
            nn.Linear(1, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU())
        self.att = selfAttention(cell)
        self.att2 = selfAttention(cell)
        self.weather = nn.Sequential(
            nn.Linear(10 * 2, cell),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([cell]),
            nn.ReLU())
        # self.norm = nn.BatchNorm1d(256+96)
        self.norm = nn.LayerNorm([256 + 96])

    def forward(self,power,weather,img,pra):

        x2 = self.weather(weather[:,-2:,:].reshape((weather.shape[0],-1)))
        x = self.input(power) #精度在2.4%
        img,_ = self.img(img[:,:,:])

        x3,_ = self.LSTM1(x)
        # y = torch.cat([x2,x3[:,-1,:]],dim=-1)
        # y = torch.cat([x1, x1], dim=-1)

        # x = x3[:,-1,:]
        # x3,_ = self.att(x,x,x)
        x3_att,_ = self.att(x3[:,-1,:])

        # x3 = x3[:,-1,:].reshape((x3.shape[0], -1))
        # out = self.out1(x3[:,-1,:] + x2 + x3_att + img[:,-1,:])
        out = self.out1(x3[:, -1, :] + x2 + x3_att + img[:, -1, :] * pra)

        out96 = self.out96(out)

        out = torch.cat([out,out96],dim=-1)
        out = self.norm(out)

        out3 = self.out3(out)

        # out = self.out(y)

        return out3 , out96

class LSTM_model3(nn.Module):
    def __init__(self):
        super(LSTM_model3, self).__init__()

        cell = 512
        self.LSTM1 = nn.LSTM(32,cell,batch_first=True,num_layers=2,bidirectional=False)

        self.img = nn.Sequential(
            nn.Linear(3, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False)
        )

        self.out1 =nn.Sequential(
            nn.Linear(cell, 1024),
            # nn.BatchNorm1d(1024),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            nn.Linear(1024, 256),
            # nn.BatchNorm1d(256),
            nn.LayerNorm([256]),
        )
        self.out3 = nn.Linear(256 + 96, 3)

        self.out96 = nn.Linear(256, 96)


        self.input = nn.Sequential(
            nn.Linear(1, 32),
            # nn.BatchNorm1d(96),
            nn.LayerNorm([32]),
            nn.ReLU())
        self.att = selfAttention(cell)
        self.att2 = selfAttention(cell)
        self.weather = nn.Sequential(
            nn.Linear(10 * 2, cell),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([cell]),
            nn.ReLU())
        # self.norm = nn.BatchNorm1d(256+96)
        self.norm = nn.LayerNorm([256 + 96])

    def forward(self,power,weather,img,pra):

        x2 = self.weather(weather[:,-2:,:].reshape((weather.shape[0],-1)))
        x = self.input(power) #精度在2.4%
        img,_ = self.img(img[:,:,:])

        x3,_ = self.LSTM1(x)
        # y = torch.cat([x2,x3[:,-1,:]],dim=-1)
        # y = torch.cat([x1, x1], dim=-1)

        # x = x3[:,-1,:]
        # x3,_ = self.att(x,x,x)
        x3_att,_ = self.att(x3[:,-1,:])

        # x3 = x3[:,-1,:].reshape((x3.shape[0], -1))
        # out = self.out1(x3[:,-1,:] + x2 + x3_att + img[:,-1,:])
        out = self.out1(x3[:, -1, :] + x2 + x3_att + img[:, -1, :] * pra)

        out96 = self.out96(out)

        out = torch.cat([out,out96],dim=-1)
        out = self.norm(out)

        out3 = self.out3(out)

        # out = self.out(y)

        return out3 , out96

class filter_model(nn.Module):
    def __init__(self):
        super(filter_model, self).__init__()
        self.out = nn.Sequential(
            nn.Linear(96, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            nn.Linear(512, 512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            nn.Linear(512, 96),
        )
    def forward(self,x):
        return self.out(x)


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


class TCN_LSTM(nn.Module):
    def __init__(self):
        super(TCN_LSTM, self).__init__()
        from TCN import TemporalConvNet

        self.backbone = TemporalConvNet(1,[1,2,4,8,32])
        self.LSTM = nn.LSTM(32, 256, batch_first=True, num_layers=3, bidirectional=False)
        self.out = nn.Linear(256,3)
    def forward(self,x):
        x1 = self.backbone(x.transpose(1,2))
        x2,_ = self.LSTM(x1.transpose(1,2))
        out = self.out(x2[:,-1,:])
        return out



class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=3, bidirectional=False))


        #关于使用哪种norm，发现batch是在batch上归一化，但是这个实验中不同的batch实际上没有什么关系，在这个层面上归一化反而会降低收敛效果
        #于是找了另外一个文本序列处理中经常用到的layernorm，可以在隐藏层的维度上进行归一化，从而不受btach的影响
        self.out = nn.Sequential(
            nn.Linear(cell+256, 512),
            nn.ReLU(),  # 不要这个激活函数，整体效果好很多
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.Linear(512, 256),
            nn.ReLU(),
            # nn.BatchNorm1d(256),
            nn.LayerNorm([256]),
            nn.Linear(256, 96)
        )

        embed_dim = 512
        num_heads = 8

        self.fc1 = nn.Sequential(
            nn.Linear(cell, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(512, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(1024, 2048),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([2048]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(2048, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(1024, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(512, 3)

    def forward(self,xt):
        # t = self.t_embedding(t.unsqueeze(1).float())

        y,_ = self.input(xt)
        # y = torch.cat([t, x[:,-1,:]], dim=-1)
        # y = self.out(y)

        y1 = self.fc1(y[:,-1,:])
        y1_att,_ = self.att1(y1)
        y2 = self.fc2(y1 + y1_att)

        y2_att, _ = self.att2(y2)
        y3 = self.fc3(y2 + y2_att)

        y3_att, _ = self.att3(y3)
        y4 = self.fc4(y3 + y3_att)

        y4_att, _ = self.att4(y4)
        y5 = self.fc5(y4 + y2 + y4_att)

        y5_att, _ = self.att5(y5)
        y = self.fc6(y5 + y1 + y5_att)

        return y


class UNet2(nn.Module):
    def __init__(self):
        super(UNet2, self).__init__()
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=3, bidirectional=False))


        embed_dim = 512
        num_heads = 8

        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(512, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(1024, 2048),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([2048]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(2048, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(1024, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(512, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(116, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )
        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
        )


    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())

        x,_ = self.input(xt)

        if flag:
            p1 = self.prompt1(prompt)
            y = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y)
        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)
        # y = self.out(y)

        y1 = self.fc1(y)
        y1_att,_ = self.att1(y1)
        y2 = self.fc2(y1 + y1_att)

        y2_att, _ = self.att2(y2)
        y3 = self.fc3(y2 + y2_att)

        y3_att, _ = self.att3(y3)
        y4 = self.fc4(y3 + y3_att)

        y4_att, _ = self.att4(y4)
        y5 = self.fc5(y4 + y2 + y4_att)

        y5_att, _ = self.att5(y5)
        y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)


# class GNet(nn.Module):
#     def __init__(self):
#         super(GNet, self).__init__()
#
#         self.backbone = nn.Sequential(
#             nn.Linear(64, 128),
#             # nn.LayerNorm([128]),
#             nn.LeakyReLU(0.2),
#             nn.Linear(128, 256),
#             # nn.LayerNorm([256]),
#             nn.LeakyReLU(0.01),
#             nn.Dropout(0.1),
#         )
#         self.att = selfAttention(256)
#
#         self.backbone2 = nn.Sequential(
#             nn.Linear(256, 256),
#             # nn.LayerNorm([256]),
#             nn.LeakyReLU(0.01),
#             nn.Dropout(0.1),
#             nn.Linear(256, 256),
#             # nn.LayerNorm([256]),
#             nn.LeakyReLU(0.01),
#             nn.Dropout(0.1),
#             nn.Linear(256, 96),
#         )
#
#         self.con = nn.Sequential(
#             nn.Linear(13, 128),
#             nn.LeakyReLU(0.1),
#             nn.Linear(128, 256),
#             nn.LayerNorm([256])
#         )
#
#
#     def forward(self,x,con):
#         con = self.con(con)
#         out = self.backbone(x)
#         x,_ = self.att(out + 10 * con)
#         out = self.backbone2(out + x)
#
#         return out

class GNet(nn.Module):
    def __init__(self):
        super(GNet, self).__init__()

        cell = 50

        self.input = nn.Sequential(
            nn.Linear(64, 48),
            nn.LayerNorm([48]),
            nn.ReLU(),
        )

        self.CNN = nn.Sequential(
            nn.Conv1d(48, cell,3,padding="same"),
        )


        self.Q = nn.Sequential(
            nn.Linear(1, 48),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([48]),
            nn.ReLU())

        # self.outCNN = nn.Sequential(
        #     nn.Linear(cell * 2, 256),
        #     nn.LayerNorm([256]),
        #     nn.ReLU(),
        #     nn.Linear(256, 96),
        # )

        self.outCNN = nn.Sequential(
            nn.Linear(cell * 2, 48),
        )

        self.weather = nn.Sequential(
            nn.Linear(7, 48),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([48]),
            nn.ReLU())

    def forward(self,power,con):
        weather = self.weather(con).unsqueeze(2)
        # x = self.input(power).unsqueeze(2)
        x = power.unsqueeze(2)
        y = torch.cat([x,weather],dim=-1)
        y= self.CNN(y)
        point = self.outCNN(y.reshape(y.shape[0],-1))
        return point

class DNet(nn.Module):
    def __init__(self):
        super(DNet, self).__init__()
        cell = 50

        self.CNN = nn.Sequential(
            nn.Conv1d(48, cell, 3, padding="same"),
        )

        self.outCNN = nn.Sequential(
            nn.Linear(cell * 3, 1),
        )

        self.backbone = nn.Sequential(
            nn.Linear(48, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 64),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.4),
            nn.Linear(64, 16),
            nn.LeakyReLU(0.01),
            nn.Dropout(0.4),
            # nn.Linear(32, 16),
            # nn.LeakyReLU(0.01),
            # nn.Dropout(0.4),
            nn.Linear(16, 1),
        )

        self.L1 = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 48),
            # nn.LayerNorm([96]),
            nn.LeakyReLU(0.01),
        )

        self.L2 = nn.Sequential(
            nn.Linear(1, 64),
            nn.LeakyReLU(0.01),
            nn.Linear(64, 48),
            # nn.LayerNorm([96]),
            nn.LeakyReLU(0.01),
        )

        self.sig = nn.Sigmoid()

        self.weather = nn.Sequential(
            nn.Linear(7, 48),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([48]),
            nn.ReLU())



    def forward(self,x,con):
        norm1 = torch.norm(x, p=1, dim=1).unsqueeze(1)
        norm1 = self.L1(norm1)
        con = self.weather(con)
        # out = self.backbone(x+norm1+con)
        # out = self.sig(out)

        x = x.unsqueeze(2)
        norm1 = norm1.unsqueeze(2)
        con = con.unsqueeze(2)

        y = torch.cat([x, con,norm1], dim=-1)
        out = self.CNN(y)
        out = self.outCNN(out.reshape((out.shape[0],-1)))
        out = self.sig(out)

        return out

class DroModel(nn.Module):
    def __init__(self):
        super(DroModel, self).__init__()

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 4),
            nn.LayerNorm([4]),
            nn.ReLU(),
        )

        self.LSTM = nn.LSTM(5, cell, batch_first=True, num_layers=2, bidirectional=False)

        self.Q = nn.Sequential(
            nn.Linear(1, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

        self.out1 = nn.Sequential(
            nn.Linear(cell, 1024),
            nn.Dropout(0.2),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            nn.Linear(1024, 512),
            nn.Dropout(0.4),
        )

        self.out2 = nn.Sequential(
            nn.LayerNorm([512]),
            nn.ReLU(),
            nn.Linear(512, 96),
            # nn.LayerNorm([256]),
        )

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

    def forward(self,power,weather):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        x = self.input(power.unsqueeze(2))
        y = torch.cat([x,weather],dim=-1)

        y,_ = self.LSTM(y)

        y = self.out1(y[:,-1,:])
        y = self.out2(y)
        return y


from blitz.utils import variational_estimator
@variational_estimator
class BayesModel(nn.Module):
    def __init__(self):
        super(BayesModel, self).__init__()
        from blitz.modules import BayesianLSTM

        cell = 256
        self.input = nn.Sequential(
            nn.Linear(1, 4),
            nn.LayerNorm([4]),
            nn.ReLU(),
        )
        self.LSTM = BayesianLSTM(5, cell)
        self.LSTM2 = BayesianLSTM(cell, cell)

        # self.LSTM = nn.LSTM(5, cell, batch_first=True, num_layers=2, bidirectional=False)

        self.out = nn.Sequential(
            nn.Linear(cell, 512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            nn.Linear(512, 96),
        )

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

    def forward(self,power,weather):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        x = self.input(power.unsqueeze(2))
        y = torch.cat([x,weather],dim=-1)
        y,_ = self.LSTM(y)
        y,_ = self.LSTM2(y)
        y = self.out(y[:,-1,:])
        return y




class IQLSTM(nn.Module):
    def __init__(self):
        super(IQLSTM, self).__init__()

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 4),
            nn.LayerNorm([4]),
            nn.ReLU(),
        )

        self.LSTM = nn.LSTM(6, cell, batch_first=True, num_layers=2, bidirectional=False)

        self.Q = nn.Sequential(
            nn.Linear(1, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

        self.out = nn.Sequential(
            nn.Linear(cell, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 96),
            # nn.LayerNorm([256]),
        )

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

    def forward(self,power,weather,q):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        q = self.Q(q).unsqueeze(2)
        x = self.input(power.unsqueeze(2))
        y = torch.cat([q,x,weather],dim=-1)

        y,_ = self.LSTM(y)

        y = self.out(y[:,-1,:])
        return y

class IQLSTM2(nn.Module):
    def __init__(self):
        super(IQLSTM2, self).__init__()

        cell = 60

        self.input = nn.Sequential(
            nn.Linear(1, 4),
            nn.LayerNorm([4]),
            nn.ReLU(),
        )

        self.LSTM = nn.LSTM(5, cell, batch_first=True, num_layers=2, bidirectional=False)

        self.Q = nn.Sequential(
            nn.Linear(1, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

        self.out = nn.Sequential(
            nn.Linear(cell*96, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 96*18),
            # nn.LayerNorm([256]),
        )

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

    def forward(self,power,weather,q):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        # q = self.Q(q).unsqueeze(2)
        x = self.input(power.unsqueeze(2))
        y = torch.cat([x,weather],dim=-1)

        y,_ = self.LSTM(y)

        y = self.out(y[:,:,:].reshape((y.shape[0],-1)))
        return y.reshape((y.shape[0],96,18))

class IQCNN(nn.Module):
    def __init__(self):
        super(IQCNN, self).__init__()

        cell = 100

        self.input = nn.Sequential(
            nn.Linear(1, 4),
            nn.LayerNorm([4]),
            nn.ReLU(),
        )

        self.CNN = nn.Sequential(
            nn.Conv1d(96, cell,3,padding="same"),
        )


        self.Q = nn.Sequential(
            nn.Linear(1, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

        self.outCNN = nn.Sequential(
            nn.Linear(cell * 5, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 96),
        )

        self.outQ = nn.Sequential(
            nn.Linear(96, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 96),
        )

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

    def forward(self,power,weather,q):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        q = self.Q(q)
        x = self.input(power.unsqueeze(2))
        y = torch.cat([x,weather],dim=-1)

        y= self.CNN(y)

        point = self.outCNN(y.reshape(y.shape[0],-1))
        Qpoint = self.outQ(point + q)

        return point , Qpoint

class IQCNN2(nn.Module):
    def __init__(self):
        super(IQCNN2, self).__init__()

        cell = 300

        self.input = nn.Sequential(
            nn.Linear(1, 4),
            nn.LayerNorm([4]),
            nn.ReLU(),
        )

        self.CNN = nn.Sequential(
            nn.Conv1d(96, cell,3,padding="same"),
        )


        self.Q = nn.Sequential(
            nn.Linear(1, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

        self.outCNN = nn.Sequential(
            nn.Linear(cell * 5, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 96),
        )

        self.outQ = nn.Sequential(
            nn.Linear(cell * 5, 1024),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            nn.Linear(1024, 96*18),
        )

        self.weather = nn.Sequential(
            nn.Linear(10 * 2, 96),
            # nn.BatchNorm1d(cell),
            nn.LayerNorm([96]),
            nn.ReLU())

    def forward(self,power,weather,q):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        # q = self.Q(q)
        x = self.input(power.unsqueeze(2))
        y = torch.cat([x,weather],dim=-1)

        y= self.CNN(y).reshape(y.shape[0],-1)

        point = self.outCNN(y)
        Qpoint = self.outQ(y)

        return point , Qpoint.reshape((y.shape[0],96,18))


class UNet3(nn.Module):
    def __init__(self):
        super(UNet3, self).__init__()
        from iTransformer import Model as iTrans
        from config import args
        self.t_embedding = nn.Sequential(
            nn.Linear(1,96),
            nn.LayerNorm([96]),
            nn.SiLU(inplace=True),
        )


        self.prompt1 = nn.Sequential(
            nn.Linear(116, 96),
            nn.LayerNorm([96]),
            nn.ReLU(inplace=True),
            )

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, 96, batch_first=True, num_layers=2, bidirectional=False))

        args.e_layers = 1
        # args.pred_len = 256
        # args.seq_len = 256
        self.model1 = iTrans(args)
        self.model2 = iTrans(args)
        self.model3 = iTrans(args)
        self.model4 = iTrans(args)
        self.model5 = iTrans(args)
        args.pred_len = 96
        self.model6 = iTrans(args)


        # self.model = iTrans(args)


    def forward(self,xt,t,prompt=None):
        t = self.t_embedding(t.unsqueeze(1).float()).unsqueeze(2)
        if prompt!=None:
            prompt = self.prompt1(prompt).unsqueeze(2)
            t = torch.cat([t,prompt],dim=2)

        # xt,_ = self.input(xt)
        # xt = xt[:, -1, :].unsqueeze(2)
        x1 = self.model1(xt,t)
        x2 = self.model2(x1,t)
        x3 = self.model3(x2,t)
        x4 = self.model4(x3,t)
        x5 = self.model5(x4+x2, t)
        x6 = self.model6(x5+x1, t)

        # x6 = self.model(xt,t)

        return x6


class UNet4(nn.Module):
    def __init__(self):
        super(UNet4, self).__init__()
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))


        embed_dim = 512
        num_heads = 8

        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(512, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(1024, 2048),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([2048]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(2048, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(1024, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(512, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(116, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )

        self.key = nn.Sequential(
            nn.Linear(36, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
        )


        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
        )
        self.prompt3 = nn.Sequential(
            nn.Linear(256 * 3, 1024),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([1024]),
            nn.ReLU(),
        )


    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())
        x,_ = self.input(xt)
        if flag:
            p1 = self.prompt1(prompt[:,:-36])
            p2 = self.key(prompt[:,-36:])
            p1 = p1 + p2
            y0 = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y0)
            # yy = self.prompt3(y0)

            y1 = self.fc1(y)
            y1_att, _ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)

            y1 = self.fc1(y)
            y1_att,_ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)

class UNet5(nn.Module):
    def __init__(self):
        super(UNet5, self).__init__()
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))


        embed_dim = 256


        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*4]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(embed_dim, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(116, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )

        self.key = nn.Sequential(
            nn.Linear(36, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
        )


        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, cell+256),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell+256]),
            nn.ReLU(),
        )
        self.prompt3 = nn.Sequential(
            nn.Linear(256 * 3, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
        )


    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())
        x,_ = self.input(xt)
        if flag:
            p1 = self.prompt1(prompt[:,:-36])
            p2 = self.key(prompt[:,-36:])
            p1 = p1 + p2
            y0 = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y0)
            # yy = self.prompt3(y0)

            y1 = self.fc1(y)
            y1_att, _ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)

            y1 = self.fc1(y)
            y1_att,_ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)

class UNet6(nn.Module):
    def __init__(self):
        super(UNet6, self).__init__()
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))


        embed_dim = 256 * 3

        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*4]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(embed_dim, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(116, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )

        self.key = nn.Sequential(
            nn.Linear(36, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
        )


        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, cell+256),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell+256]),
            nn.ReLU(),
        )
        self.prompt3 = nn.Sequential(
            nn.Linear(256 * 3, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
        )


    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())
        x,_ = self.input(xt)
        if flag:
            p1 = self.prompt1(prompt[:,:-36])
            p2 = self.key(prompt[:,-36:])
            p1 = p1 + p2
            y0 = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y0)
            # yy = self.prompt3(y0)

            y1 = self.fc1(y)
            y1_att, _ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)

            y1 = self.fc1(y)
            y1_att,_ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)


class UNet7(nn.Module):
    def __init__(self):
        super(UNet7, self).__init__()
        from model_torch2 import iTModel
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))


        embed_dim = 512

        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*4]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(embed_dim, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(96, 256),
            nn.LayerNorm([256]),
            # nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )

        self.key = nn.Sequential(
            nn.Linear(36, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
        )


        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, cell+256),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell+256]),
            nn.ReLU(),
        )
        self.prompt3 = nn.Sequential(
            nn.Linear(256 * 3, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
        )

        self.it = torch.load("./log/iTModel_best.pth")

    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())
        x,_ = self.input(xt)
        if flag:
            #这里的x1,x2,x3是为了构造iTModel的输入格式
            x1 = prompt[:,:96].unsqueeze(2)
            x2 = prompt[:,96:(96+20)].reshape((xt.shape[0],2,10))
            x3 = prompt[:,-36:].reshape((xt.shape[0],12,3))
            p = self.it(x1,x2,x3).squeeze(2)
            p1 = self.prompt1(p)

            y0 = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y0)

            y1 = self.fc1(y)
            y1_att, _ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)

            y1 = self.fc1(y)
            y1_att,_ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)

class UNet8(nn.Module):
    def __init__(self):
        super(UNet8, self).__init__()
        from model_torch2 import iTModel
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))


        embed_dim = 384

        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*4]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(embed_dim, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(96, 256),
            nn.LayerNorm([256]),
            # nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )

        self.key = nn.Sequential(
            nn.Linear(36, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
        )


        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, cell+256),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell+256]),
            nn.ReLU(),
        )
        self.prompt3 = nn.Sequential(
            nn.Linear(256 * 3, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
        )

        self.it = torch.load("./log/iTModel_best.pth")

    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())
        x,_ = self.input(xt)
        if flag:
            #这里的x1,x2,x3是为了构造iTModel的输入格式
            x1 = prompt[:,:96].unsqueeze(2)
            x2 = prompt[:,96:(96+20)].reshape((xt.shape[0],2,10))
            x3 = prompt[:,-36:].reshape((xt.shape[0],12,3))
            p = self.it(x1,x2,x3).squeeze(2)
            p1 = self.prompt1(p)

            y0 = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y0)

            y1 = self.fc1(y)
            y1_att, _ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)

            y1 = self.fc1(y)
            y1_att,_ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)

class UNet9(nn.Module):
    def __init__(self):
        super(UNet9, self).__init__()
        from model_torch2 import iTModel
        self.t_embedding = nn.Sequential(
            nn.Linear(1,32),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([32]),
            nn.Linear(32,256)
        )

        cell = 256

        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))


        embed_dim = 1024

        self.fc1 = nn.Sequential(
            nn.Linear(cell+256, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att1 = selfAttention(embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att2 = selfAttention(embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*4]),
            nn.ReLU(),
            )

        self.att3 = selfAttention(embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
            )

        self.att4 = selfAttention(embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim]),
            nn.ReLU(),
            )

        self.att5 = selfAttention(embed_dim)

        self.fc6 = nn.Linear(embed_dim, 96)

        self.prompt1 = nn.Sequential(
            nn.Linear(96, 256),
            nn.LayerNorm([256]),
            # nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
            )

        self.key = nn.Sequential(
            nn.Linear(36, 256),
            nn.LayerNorm([256]),
            nn.ReLU(),
            # nn.Linear(256, 256),
            # nn.LayerNorm([256]),
            # nn.ReLU(),
        )


        self.prompt2 = nn.Sequential(
            nn.Linear(256*3, cell+256),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([cell+256]),
            nn.ReLU(),
        )
        self.prompt3 = nn.Sequential(
            nn.Linear(256 * 3, embed_dim*2),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([embed_dim*2]),
            nn.ReLU(),
        )

        self.it = torch.load("./log/iTModel_best.pth")

    def forward(self,xt,t,prompt=0,flag=0):
        t = self.t_embedding(t.unsqueeze(1).float())
        x,_ = self.input(xt)
        if flag:
            #这里的x1,x2,x3是为了构造iTModel的输入格式
            x1 = prompt[:,:96].unsqueeze(2)
            x2 = prompt[:,96:(96+20)].reshape((xt.shape[0],2,10))
            x3 = prompt[:,-36:].reshape((xt.shape[0],12,3))
            p = self.it(x1,x2,x3).squeeze(2)
            p1 = self.prompt1(p)

            y0 = torch.cat([t, x[:, -1, :],p1], dim=-1)
            y = self.prompt2(y0)

            y1 = self.fc1(y)
            y1_att, _ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        else:
            y = torch.cat([t, x[:,-1,:]], dim=-1)

            y1 = self.fc1(y)
            y1_att,_ = self.att1(y1)
            y2 = self.fc2(y1 + y1_att)

            y2_att, _ = self.att2(y2)
            y3 = self.fc3(y2 + y2_att)

            y3_att, _ = self.att3(y3)
            y4 = self.fc4(y3 + y3_att)

            y4_att, _ = self.att4(y4)
            y5 = self.fc5(y4 + y2 + y4_att)

            y5_att, _ = self.att5(y5)
            y = self.fc6(y5 + y1 + y5_att)

        return y.unsqueeze(2)

class iTUNet(nn.Module):
    """
    Paper link: https://arxiv.org/abs/2310.06625
    """
    def __init__(self):
        from config import args as configs
        from layers.Transformer_EncDec import Encoder, EncoderLayer
        from layers.SelfAttention_Family import FullAttention, AttentionLayer
        from layers.Embed import DataEmbedding_inverted,DataEmbedding
        super(iTUNet, self).__init__()
        self.task_name = configs.task_name
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.output_attention = configs.output_attention

        configs.e_layers = 1
        cell = 256
        configs.d_model = cell *4
        # Embedding
        self.enc_embedding = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        self.enc_embedding2 = DataEmbedding_inverted(configs.seq_len, configs.d_model, configs.embed, configs.freq,
                                                    configs.dropout)
        # Encoder
        self.encoder1 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # configs.d_model = cell*2
        # Encoder
        self.encoder2 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # configs.d_model = cell*4
        # Encoder
        self.encoder3 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # configs.d_model = cell*2
        # Encoder
        self.encoder4 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

        # configs.d_model = cell
        # Encoder
        self.encoder5 = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for l in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )
        # Decoder
        self.projection5 = nn.Linear(configs.d_model, configs.pred_len, bias=True)


        self.t_embedding = nn.Sequential(
            nn.Linear(1, 48),
            nn.SiLU(),
            # nn.BatchNorm1d(32),
            nn.LayerNorm([48]),
            nn.Linear(48, 96)
        )

        self.prompt1 = nn.Sequential(
            nn.Linear(116, 96*2),
            nn.LayerNorm([96*2]),
            nn.ReLU(),
        )

        self.key = nn.Sequential(
            nn.Linear(36, 96),
            nn.LayerNorm([96]),
            nn.ReLU(),
        )

        self.enc1 = nn.Sequential(
            nn.Linear(4, 1),
            nn.LayerNorm([1]),
            nn.ReLU(),
        )
        self.enc2 = nn.Sequential(
            nn.Linear(1, 1),
            nn.LayerNorm([1]),
            nn.ReLU(),
        )

    def forward(self, x_enc,t,prompt=0,flag=0):
        x_mark_enc = self.t_embedding(t.unsqueeze(1).float()).unsqueeze(2)
        xt = self.enc2(x_mark_enc)
        #整合时间特征列
        if flag!=0:
            p1 = self.prompt1(prompt[:, :-36]).reshape((x_enc.shape[0],96,2))
            p2 = self.key(prompt[:, -36:]).unsqueeze(2)
            x_mark_enc = torch.cat([x_mark_enc,p1,p2], dim=-1)
            xt = self.enc1(x_mark_enc)
        # Normalization from Non-stationary Transformer
        # means = x_enc.mean(1, keepdim=True).detach()
        # x_enc = x_enc - means
        # stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
        # x_enc /= stdev

        _, _, N = x_enc.shape
        # Embedding
        enc_out = self.enc_embedding(x_enc, x_mark_enc)
        enc_out2 = self.enc_embedding2(x_enc+xt, x_mark_enc)

        x1, attns = self.encoder1(enc_out+enc_out2, attn_mask=None)

        x2, attns = self.encoder2(x1, attn_mask=None)

        x3, attns = self.encoder3(x2, attn_mask=None)

        x4, attns = self.encoder4(x3+x2, attn_mask=None)

        x5, attns = self.encoder5(x4+x1, attn_mask=None)
        dec_out = self.projection5(enc_out).permute(0, 2, 1)[:, :, :N]

        # De-Normalization from Non-stationary Transformer
        # dec_out = dec_out * (stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))
        # dec_out = dec_out + (means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1))

        return dec_out



class VAE(nn.Module):
    def __init__(self):
        super(VAE, self).__init__()

        cell = 512
        self.input = nn.Sequential(
            nn.Linear(1, 32),
            nn.LSTM(32, cell, batch_first=True, num_layers=2, bidirectional=False))

        self.fc = nn.Sequential(
            nn.Linear(cell, 512),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([512]),
            nn.ReLU(),
            nn.Linear(512, 256),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([256]),
            nn.ReLU(),
            nn.Linear(256, 32),
            # nn.BatchNorm1d(512),
            nn.LayerNorm([32]),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.LayerNorm([64]),
            nn.ReLU(),
            nn.Linear(64, 96),
        )


    def forward(self,xt):
        x,_ = self.input(xt)
        x = self.fc(x[:,-1,:])
        return x.unsqueeze(2)


class GdTransformer(nn.Module):
    def __init__(self):
        super(GdTransformer, self).__init__()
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
        self.model_m = iTrans(args)
        self.model_q = iTrans(args)
        # self.relu = nn.ReLU()
        self.sig = nn.Sigmoid()
    def forward(self,xt,weather,img):
        weather = self.weather(weather[:, -2:, :].reshape((weather.shape[0], -1))).unsqueeze(2)
        img, _ = self.img(img[:, :, :])
        img = img[:, -1, :].unsqueeze(2)
        t = torch.cat([weather,img],dim=-1)
        xt = xt.unsqueeze(2)
        out_m = self.model_m(xt, t)
        out_q = self.model_q(xt, t)
        # out_q[out_q<=0] = 1e-7
        out_q = self.sig(out_q) + 1e-5
        out = torch.cat([out_m, out_q], dim=-1)
        return out


if __name__ == '__main__':
    # model=mobile_pfn(cfg_mnet)
    import numpy as np
    # model = MobileNetV1()
    # model=mobile_pfn(cfg_mnet)
    num_class = 3
    num_segments = 6
    # model = MobileNetV1()
    # model = CnnPower()
    # model = pre_noise_model()
    # model = LSTM_model()
    # model = CNN_model()
    model = UNet()
    # model.to("cuda:0")
    model.eval()
    # model.cuda()
    model.to("cpu")
    import time
    import numpy as np

    input1 = np.random.random(size=(8,96,15))
    input1 = np.array(input1, dtype=np.float32)
    input1 = torch.from_numpy(input1).cpu()

    input2 = np.random.random(size=(8, 1, 15, 5))
    input2 = np.array(input2, dtype=np.float32)
    input2 = torch.from_numpy(input2).cpu()

    input3 = np.random.random(size=(8, 96,1))
    input3 = np.array(input3, dtype=np.float32)
    input3 = torch.from_numpy(input3).cpu()

    input4 = np.random.random(size=(8,))
    input4 = np.array(input4, dtype=np.float32)
    input4 = torch.from_numpy(input4).cpu()

    start = time.time()
    for i in range(200):
        # output = model(input3,input1,input2)
        # output = model(input3.reshape((8,96)),input4)
        # output = model(input1)
        output = model(input3,input4)
    # output=model(torch.from_numpy(input).to("cuda:0"))
    end = time.time()
    # print(output)
    print("所需要的时间：", round((end - start) / 200, 4))



