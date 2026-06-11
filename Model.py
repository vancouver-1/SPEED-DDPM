import math

import torch
from torch import nn


class selfAttention(nn.Module):
    # dim_in: int  # input dimension
    # dim_k: int   # key and query dimension
    # dim_v: int   # value dimension
    # num_heads: int  # number of heads, for each head, dim_* = dim_* // num_heads

    def __init__(self, dim_in, dim_k, dim_v, num_heads=8):
        super(selfAttention, self).__init__()
        assert dim_k % num_heads == 0 and dim_v % num_heads == 0, "dim_k and dim_v must be multiple of num_heads"
        self.dim_in = dim_in
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.num_heads = num_heads
        self.linear_q = nn.Linear(dim_in, dim_k, bias=True)
        self.linear_k = nn.Linear(dim_in, dim_k, bias=True)
        self.linear_v = nn.Linear(dim_in, dim_v, bias=True)
        self._norm_fact = 1 / math.sqrt(dim_k // num_heads)
        self.out = nn.Linear(dim_v,dim_in)
        self.dropout = nn.Dropout(p=0.1)
        self.norm = nn.LayerNorm([dim_in])


    def forward(self, x):
        # x: tensor of shape (batch, n, dim_in)
        batch, n, dim_in = x.shape
        assert dim_in == self.dim_in

        nh = self.num_heads
        dk = self.dim_k // nh  # dim_k of each head
        dv = self.dim_v // nh  # dim_v of each head

        q = self.linear_q(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        k = self.linear_k(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        v = self.linear_v(x).reshape(batch, n, nh, dv).transpose(1, 2)  # (batch, nh, n, dv)

        dist = torch.matmul(q, k.transpose(2, 3)) * self._norm_fact  # batch, nh, n, n
        dist = torch.softmax(dist, dim=-1)  # batch, nh, n, n

        att = torch.matmul(dist, v)  # batch, nh, n, dv
        att = att.transpose(1, 2).reshape(batch, n, self.dim_v)  # batch, n, dim_v
        att = self.dropout(self.out(att))
        att = self.norm(att + x)

        return att,None


class crossAttention(nn.Module):
    def __init__(self, dim, num_heads=8):
        super(crossAttention, self).__init__()
        assert dim % num_heads == 0, "dim must be multiple of num_heads"
        self.dim = dim
        self.num_heads = num_heads
        self.linear_q = nn.Linear(dim, dim, bias=True)
        self.linear_k = nn.Linear(dim, dim, bias=True)
        self.linear_v = nn.Linear(dim, dim, bias=True)
        self._norm_fact = 1 / math.sqrt(dim // num_heads)
        self.out = nn.Linear(dim,dim)
        self.dropout = nn.Dropout(p=0.1)
        self.norm1 = nn.LayerNorm([dim])
        self.norm2 = nn.LayerNorm([dim])

    def forward(self, x, context=None):
        # x (q): tensor of shape (batch, n, dim_in)
        # context (kv): tensor of shape (batch, n, dim_in)

        context = context if context is not None else x
        x = x if x is not None else context

        batch, n, dim_in = x.shape
        assert dim_in == self.dim

        nh = self.num_heads
        dk = self.dim // nh  # dim_k of each head
        dv = self.dim // nh  # dim_v of each head

        q = self.linear_q(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        k = self.linear_k(context).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        v = self.linear_v(context).reshape(batch, n, nh, dv).transpose(1, 2)  # (batch, nh, n, dv)

        dist = torch.matmul(q, k.transpose(2, 3)) * self._norm_fact  # batch, nh, n, n
        dist = torch.softmax(dist, dim=-1)  # batch, nh, n, n

        att = torch.matmul(dist, v)  # batch, nh, n, dv
        att = att.transpose(1, 2).reshape(batch, n, self.dim)  # batch, n, dim_v
        att = self.norm1(att+x)
        x = self.dropout(self.out(att))
        att = self.norm2(att + x)

        return att



class UNet(nn.Module):
    def __init__(self):
        super(UNet, self).__init__()
        cell = 48

        self.t_embedding = nn.Sequential(
            nn.Linear(1, 32),
            nn.SiLU(),
            nn.LayerNorm([32]),
            nn.Linear(32, cell)
        )
        # self.pt = nn.Sequential(
        #     nn.Linear(1, 12),
        # )

        embed_dim = 128 * 4
        nf = 9
        input_dim=5*nf+nf+1

        self.input = nn.Linear(nf+1,input_dim)

        self.fc1 = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm([embed_dim]),
            nn.LeakyReLU(0.1),
            )

        self.att1 = selfAttention(embed_dim,embed_dim,embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            nn.LayerNorm([embed_dim*2]),
            nn.LeakyReLU(0.1),
            )

        self.att2 = selfAttention(embed_dim*2,embed_dim*2,embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            nn.LayerNorm([embed_dim*4]),
            nn.LeakyReLU(0.1),
            )

        self.att3 = selfAttention(embed_dim*4,embed_dim*4,embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            nn.LayerNorm([embed_dim*2]),
            nn.LeakyReLU(0.1),
            )

        self.att4 = selfAttention(embed_dim*2,embed_dim*2,embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            nn.LayerNorm([embed_dim]),
            nn.LeakyReLU(0.1),
            )

        self.att5 = selfAttention(embed_dim,embed_dim,embed_dim)

        self.fc6 = nn.Linear(embed_dim, nf)

        self.pos = nn.Parameter(torch.zeros((1,cell,nf)))

        # self.cross1 = nn.MultiheadAttention(cell,num_heads=4,batch_first=True)
        # self.cross2 = nn.MultiheadAttention(cell, num_heads=4, batch_first=True)
        # self.cross3 = nn.MultiheadAttention(cell, num_heads=4, batch_first=True)
        # self.cross4 = nn.MultiheadAttention(cell, num_heads=4, batch_first=True)
        # self.cross5 = nn.MultiheadAttention(cell, num_heads=4, batch_first=True)


    #拿出fc1,fc2的特征，经过降采样，叠加起来，预测功率，降采样的特征再升采样，并叠加到UNet的另外一边。
    def forward(self,xt,t,prompt=None):
        nf = xt.shape[2]
        t = self.t_embedding(t.unsqueeze(1).float()).unsqueeze(2)
        pos = self.pos.repeat(xt.shape[0],1,1)
        xt = xt + pos
        if prompt is not None:
            p = torch.cat([t, prompt], dim=-1)
            # p = p.permute(0,2,1)
            x = torch.cat([xt, p], -1)
        else:
            # p = t
            x = torch.cat([xt, t], -1)
            x = self.input(x)

        y1 = self.fc1(x)
        y1_att, _ = self.att1(y1)
        y2 = self.fc2(y1 + y1_att)

        y2_att, _ = self.att2(y2)
        y3 = self.fc3(y2 + y2_att)

        y3_att, _ = self.att3(y3)
        y4 = self.fc4(y3 + y3_att)

        y4_att, _ = self.att4(y4)
        y5 = self.fc5(y4 + (y2 + y2) / 2 + y4_att)  # 原本是y2的，这里替换为u2了

        y5_att, _ = self.att5(y5)
        y = self.fc6(y5 + (y1 + y1) / 2 + y5_att)  # 原本是y1的，这里替换为u1了

        # 利用位置编码，进行交叉注意力的提取
        # pos = pos.permute((0, 2, 1))
        # pos, _ = self.cross1(pos, y2.permute((0, 2, 1)), y2.permute((0, 2, 1)))
        # pos, _ = self.cross2(pos, y3.permute((0, 2, 1)), y3.permute((0, 2, 1)))
        # pos, _ = self.cross3(pos, y4.permute((0, 2, 1)), y4.permute((0, 2, 1)))
        # pos, _ = self.cross4(pos, y5.permute((0, 2, 1)), y5.permute((0, 2, 1)))
        # pos, _ = self.cross5(pos, y.permute((0, 2, 1)), y.permute((0, 2, 1)))
        # pos = pos.permute((0, 2, 1))

        return y



class UNet2(nn.Module):
    def __init__(self):
        super(UNet2, self).__init__()
        cell = 48

        # self.t_embedding = nn.Sequential(
        #     nn.Linear(1, 32),
        #     nn.SiLU(),
        #     nn.LayerNorm([32]),
        #     nn.Linear(32, cell)
        # )
        self.time_embedding = nn.Embedding(1000, cell)
        nn.init.constant_(self.time_embedding.weight, 0.)

        embed_dim = 128
        nf = 9
        input_dim=5*nf+nf +1 # feature是5，xt是1，point是1

        self.input1 = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm([embed_dim]),
            # nn.LeakyReLU(0.1),
            nn.Linear(embed_dim, input_dim),
            )

        self.input2 = nn.Sequential(
            nn.Linear(nf+1, embed_dim),
            nn.LayerNorm([embed_dim]),
            # nn.LeakyReLU(0.1),
            nn.Linear(embed_dim, input_dim),
            )

        self.fc1 = nn.Sequential(
            nn.Linear(input_dim, embed_dim),
            nn.LayerNorm([embed_dim]),
            nn.LeakyReLU(0.1),
            )

        self.att1 = selfAttention(embed_dim,embed_dim,embed_dim)

        self.fc2 = nn.Sequential(
            nn.Linear(embed_dim, embed_dim*2),
            nn.LayerNorm([embed_dim*2]),
            nn.LeakyReLU(0.1),
            )

        self.att2 = selfAttention(embed_dim*2,embed_dim*2,embed_dim*2)

        self.fc3 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim*4),
            nn.LayerNorm([embed_dim*4]),
            nn.LeakyReLU(0.1),
            )

        self.att3 = selfAttention(embed_dim*4,embed_dim*4,embed_dim*4)

        self.fc4 = nn.Sequential(
            nn.Linear(embed_dim*4, embed_dim*2),
            nn.LayerNorm([embed_dim*2]),
            nn.LeakyReLU(0.1),
            )

        self.att4 = selfAttention(embed_dim*2,embed_dim*2,embed_dim*2)

        self.fc5 = nn.Sequential(
            nn.Linear(embed_dim*2, embed_dim),
            nn.LayerNorm([embed_dim]),
            nn.LeakyReLU(0.1),
            )

        self.att5 = selfAttention(embed_dim,embed_dim,embed_dim)

        self.fc6 = nn.Linear(embed_dim, nf)

        # self.pos = nn.Parameter(torch.zeros((1,cell,nf)))

        # from Model import CertaintyTransformer
        # gd = CertaintyTransformer()
        # self.pointModel = torch.load("./log/CertaintyTransformer.pth")


    def forward(self,x,t,prompt=None):
        nf = x.shape[2]
        # t = self.t_embedding(t.unsqueeze(1).float()).unsqueeze(2)
        t = self.time_embedding(t).unsqueeze(2)
        xt = x + t.repeat(1,1,nf)
        if prompt is not None:
            # point = self.pointModel(prompt)
            xt = torch.cat([xt,t, prompt], -1)
            xt = self.input1(xt)
        else:
            xt = torch.cat([xt, t], -1)
            xt = self.input2(xt)

        y1 = self.fc1(xt)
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

        return y



class FeedForward(nn.Module):
    def __init__(self, input_dim,output_dim, d_ff=512, dropout=0.1):
        super().__init__()
        self.linear_1 = nn.Linear(input_dim, d_ff)
        self.dropout = nn.Dropout(dropout)
        self.linear_2 = nn.Linear(d_ff, output_dim)
        self.relu = nn.LeakyReLU(0.1)

    def forward(self, x):
        x = self.dropout(self.relu(self.linear_1(x)))
        x = self.linear_2(x)
        return x
import torch
import torch.nn as nn

# 定义一个基本的卷积模块，包括卷积、批归一化和ReLU激活
class BasicConv(nn.Module):
    def __init__(self, in_planes, out_planes, kernel_size, stride=1, padding=0, dilation=1, groups=1, relu=True, bn=True, bias=False):
        super(BasicConv, self).__init__()
        self.out_channels = out_planes
        # 定义卷积层
        self.conv = nn.Conv2d(in_planes, out_planes, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        # 条件性地添加批归一化层
        self.bn = nn.BatchNorm2d(out_planes, eps=1e-5, momentum=0.01, affine=True) if bn else None
        # 条件性地添加ReLU激活函数
        self.relu = nn.ReLU() if relu else None

    def forward(self, x):
        x = self.conv(x)  # 应用卷积
        if self.bn is not None:
            x = self.bn(x)  # 应用批归一化
        if self.relu is not None:
            x = self.relu(x)  # 应用ReLU
        return x

# 定义ZPool模块，结合最大池化和平均池化结果
class ZPool(nn.Module):
    def forward(self, x):
        # 结合最大值和平均值
        return torch.cat((torch.max(x, 1)[0].unsqueeze(1), torch.mean(x, 1).unsqueeze(1)), dim=1)

# 定义注意力门，用于根据输入特征生成注意力权重
class AttentionGate(nn.Module):
    def __init__(self):
        super(AttentionGate, self).__init__()
        kernel_size = 7  # 设定卷积核大小
        self.compress = ZPool()  # 使用ZPool模块
        self.conv = BasicConv(2, 1, kernel_size, stride=1, padding=(kernel_size - 1) // 2, relu=False)  # 通过卷积调整通道数

    def forward(self, x):
        x_compress = self.compress(x)  # 应用ZPool
        x_out = self.conv(x_compress)  # 通过卷积生成注意力权重
        scale = torch.sigmoid_(x_out)  # 应用Sigmoid激活
        return x * scale  # 将注意力权重乘以原始特征

# 定义TripletAttention模块，结合了三种不同方向的注意力门
class TripletAttention(nn.Module):
    def __init__(self, no_spatial=False):
        super(TripletAttention, self).__init__()
        self.cw = AttentionGate()  # 定义宽度方向的注意力门
        self.hc = AttentionGate()  # 定义高度方向的注意力门
        self.no_spatial = no_spatial  # 是否忽略空间注意力
        if not no_spatial:
            self.hw = AttentionGate()  # 定义空间方向的注意力门

    def forward(self, x):
        # 应用注意力门并结合结果
        x_perm1 = x.permute(0, 2, 1, 3).contiguous()  # 转置以应用宽度方向的注意力
        x_out1 = self.cw(x_perm1)
        x_out11 = x_out1.permute(0, 2, 1, 3).contiguous()  # 还原转置
        x_perm2 = x.permute(0, 3, 2, 1).contiguous()  # 转置以应用高度方向的注意力
        x_out2 = self.hc(x_perm2)
        x_out21 = x_out2.permute(0, 3, 2, 1).contiguous()  # 还原转置
        if not self.no_spatial:
            x_out = self.hw(x)  # 应用空间注意力
            x_out = 1 / 3 * (x_out + x_out11 + x_out21)  # 结合三个方向的结果
        else:
            x_out = 1 / 2 * (x_out11 + x_out21)  # 结合两个方向的结果（如果no_spatial为True）
        return x_out


import torch.nn.functional as F


# class WeightAwareResBlock(nn.Module):
#     """带权重感知的残差块"""
#
#     def __init__(self, in_c, out_c, time_emb_dim):
#         super().__init__()
#
#         self.time_mlp = nn.Linear(time_emb_dim, out_c)  # 用时间步特征生成权重
#         self.norm = nn.GroupNorm(8, in_c)
#         self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)
#
#     def forward(self, x, t_emb):
#         # 将时间步嵌入映射到卷积输出的权重
#         if x.dim() == 3:  # 如果 x 是三维张量，添加一个额外的维度
#             x = x.unsqueeze(2)  # 变成 [B, C, 1, 1]
#
#         # 归一化和卷积
#         h = self.norm(x)
#         h = F.silu(h)
#         h = self.conv(h)
#         time_scale = self.time_mlp(t_emb.squeeze(-1).squeeze(-1))  # [B, C]
#         time_scale = time_scale.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1] 扩展维度
#         # 应用时间步特征缩放卷积输出
#         return x + h * time_scale  # 返回带有时间感知的残差特征
#
# class UNet3(nn.Module):
#     def __init__(self):
#         super(UNet3, self).__init__()
#
#         # 设置时间步嵌入的维度
#         time_emb_dim = 128  # 时间步特征的嵌入维度
#         num_layers = 4
#         # 初始化时间步嵌入层
#         self.time_embedding = nn.Embedding(1000, 48)  # 1000 是时间步的数量
#         nn.init.constant_(self.time_embedding.weight, 0.)
#         self.res_blocks = nn.ModuleList([WeightAwareResBlock(48, 48, time_emb_dim) for _ in range(num_layers)])
#
#         embed_dim = 256
#         nf = 1  # 通道数
#         input_dim = 7 * nf  # 输入特征维度
#
#         # 定义输入层
#         self.input = nn.Sequential(
#             nn.Linear(input_dim, embed_dim // 2),
#             nn.LayerNorm([embed_dim // 2]),
#             nn.SiLU(),
#             nn.Linear(embed_dim // 2, embed_dim),
#         )
#
#         # 定义 xt 层
#         self.xt = nn.Sequential(
#             nn.Linear(nf, embed_dim // 2),
#             nn.LayerNorm([embed_dim // 2]),
#             nn.Linear(embed_dim // 2, embed_dim),
#         )
#
#
#
#
#
#         # 注意力层
#         self.p2p_layers = torch.nn.ModuleList([crossAttention(embed_dim * (i + 1)) for i in range(num_layers - 1)])
#         self.p2x_layers = torch.nn.ModuleList([crossAttention(embed_dim * (i + 1)) for i in range(num_layers)])
#         self.x2x_layers = torch.nn.ModuleList([crossAttention(embed_dim * (i + 1)) for i in range(num_layers)])
#
#         # Feedforward 层
#         self.xt_layers = torch.nn.ModuleList([FeedForward(embed_dim * (i + 1), embed_dim * (i + 2)) for i in range(num_layers - 1)])
#         self.prompt_layers = torch.nn.ModuleList([FeedForward(embed_dim * (i + 1), embed_dim * (i + 2)) for i in range(num_layers - 1)])
#
#         self.out = nn.Linear(embed_dim * 4, nf)
#         self.out2 = nn.Linear(nf, nf)
#
#     def forward(self, x, t, prompt=None):
#         # 获取时间步嵌入
#         t_emb = self.time_embedding(t)  # [B, time_emb_dim]
#         print(t_emb.shape)
#         # 将时间步嵌入调整为适当的形状
#         t_emb = t_emb.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
#
#         # 将时间嵌入传递到每个残差块
#         for block in self.res_blocks:
#             x = block(x, t_emb)  # 每个残差块注入时间步特征
#
#         # 继续进行模型的后续计算
#         x = x.squeeze(-1)  # 移除多余的维度
#
#         xt = self.xt(x)
#
#         if prompt is None:
#             # 自注意力部分
#             for i in range(len(self.x2x_layers) - 1):
#                 xt = self.x2x_layers[i](xt, xt)
#                 xt = self.xt_layers[i](xt)
#             xt = self.x2x_layers[-1](xt, xt)
#             xt = self.out(xt)
#
#         else:
#             prompt = self.input(prompt)
#
#             for i in range(len(self.p2x_layers) - 1):
#                 # 交叉注意力
#                 xt = (self.p2x_layers[i](prompt, xt) + xt) / 2
#                 prompt = self.p2p_layers[i](xt, prompt)
#
#                 # 自注意力
#                 xt = self.x2x_layers[i](xt, xt)
#
#                 # 隐藏层单元增加
#                 xt = self.xt_layers[i](xt)
#                 prompt = self.prompt_layers[i](prompt)
#
#             xt = (self.p2x_layers[-1](prompt, xt) + xt) / 2
#             xt = self.x2x_layers[-1](xt, xt)
#             xt = self.out(xt)
#
#         xt = self.out2(xt + x)
#
#         return xt

class WeightAwareResBlock(nn.Module):
    """带权重感知的残差块"""

    def __init__(self, in_c, out_c, time_emb_dim):
        super().__init__()

        self.time_mlp = nn.Linear(time_emb_dim, out_c)
        self.norm = nn.GroupNorm(8, in_c)
        self.conv = nn.Conv2d(in_c, out_c, 3, padding=1)

    def forward(self, x, t_emb):
        if x.dim() == 3:  # 如果 x 是三维张量，添加一个额外的维度
            x = x.unsqueeze(2)  # 变成 [B, C, 1, 1]

        # print("Before normalization, x.shape: ", x.shape)  # 打印 x 的形状
        h = self.norm(x)
        # print("After normalization, h.shape: ", h.shape)  # 打印经过归一化后的 h 的形状
        h = F.silu(h)

        h = self.conv(h)


        # 时间特征调制
        time_scale = self.time_mlp(t_emb.squeeze(-1).squeeze(-1))  # [B, C]
        time_scale = time_scale.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]
        return x + h * time_scale  # 动态缩放特征
class UNet3(nn.Module):
    def __init__(self):
        super(UNet3, self).__init__()
        # SPEED 部分：时间步嵌入和残差块
        time_emb_dim = 64
        num_layers = 4

        # 初始化时间步嵌入
        self.time_embed = nn.Sequential(
            nn.Linear(1, time_emb_dim),
            nn.SiLU(),
            nn.Linear(time_emb_dim, time_emb_dim),
            nn.Dropout(0.1)  # 增强鲁棒性
        )

        self.res_blocks = nn.ModuleList([WeightAwareResBlock(48, 48, time_emb_dim) for _ in range(num_layers)])

        cell = 48
        self.time_embedding = nn.Embedding(1000, cell)
        nn.init.constant_(self.time_embedding.weight, 0.)

        embed_dim = 256
        nf = 1
        input_dim=7*nf

        self.input = nn.Sequential(
            nn.Linear(input_dim, embed_dim//2),
            nn.LayerNorm([embed_dim//2]),
            # nn.LeakyReLU(0.1),
            nn.SiLU(),
            nn.Linear(embed_dim//2, embed_dim),
            )

        self.xt = nn.Sequential(
            nn.Linear(nf, embed_dim//2),
            nn.LayerNorm([embed_dim//2]),
            # nn.LeakyReLU(0.1),
            nn.Linear(embed_dim//2, embed_dim),
            )

        # 注意力层

        self.p2p_layers = torch.nn.ModuleList([
                crossAttention(embed_dim*(i+1)) for i in range(num_layers-1)
            ])
        self.p2x_layers = torch.nn.ModuleList([
            crossAttention(embed_dim * (i + 1)) for i in range(num_layers)
        ])
        self.x2x_layers = torch.nn.ModuleList([
            crossAttention(embed_dim * (i + 1)) for i in range(num_layers)
        ])

        # feedforward层
        self.xt_layers = torch.nn.ModuleList([
            FeedForward(embed_dim * (i + 1), embed_dim * (i + 2)) for i in range(num_layers - 1)
        ])
        self.prompt_layers = torch.nn.ModuleList([
                FeedForward(embed_dim*(i+1),embed_dim*(i+2)) for i in range(num_layers-1)
            ])

        self.out = nn.Linear(embed_dim*4,nf)

        self.out2 = nn.Linear(nf,nf)

        # self.triplet_attn = TripletAttention()
    def forward(self,x,t,prompt=None):
        # speed 部分：时间步嵌入增强
        t_emb = self.time_embed(t.float().unsqueeze(-1))  # [B, time_emb_dim]
        t_emb = t_emb.unsqueeze(-1).unsqueeze(-1)  # [B, C, 1, 1]

        for block in self.res_blocks:
            x = block(x, t_emb)  # 每个残差块注入时间信息
        x = x.squeeze(-1)
        nf = x.shape[2]
        t = self.time_embedding(t).unsqueeze(2)
        xt = x + t.repeat(1,1,nf)

        xt = self.xt(xt)

        if prompt is None:
            # 自注意力
            for i in range(len(self.x2x_layers)-1):
                xt = self.x2x_layers[i](xt, xt)
                xt = self.xt_layers[i](xt)
            xt = self.x2x_layers[-1](xt, xt)
            xt = self.out(xt)

        else:
            prompt = self.input(prompt)

            for i in range(len(self.p2x_layers)-1):
                # 交叉注意力
                xt = (self.p2x_layers[i](prompt,xt) + xt)/2
                prompt = self.p2p_layers[i](xt,prompt)

                # 自注意力
                xt = self.x2x_layers[i](xt, xt)

                # 隐藏层单元提高数量
                xt = self.xt_layers[i](xt)
                prompt = self.prompt_layers[i](prompt)

            xt = (self.p2x_layers[-1](prompt,xt) + xt)/2
            xt = self.x2x_layers[-1](xt, xt)
            xt = self.out(xt)

        xt = self.out2(xt+x)

        return xt

class iTModel2(nn.Module):
    def __init__(self):
        super(iTModel2, self).__init__()
        from iTransformer import Model as iTrans
        from model_config import args
        cell = 96

        self.t_embedding = nn.Sequential(
            nn.Linear(1, 32),
            nn.SiLU(),
            nn.LayerNorm([32]),
            nn.Linear(32, cell)
        )

        args.e_layers = 2
        args.pred_len = cell
        args.seq_len = cell
        self.model = iTrans(args)

    def forward(self,xt,t,prompt=None):
        t = self.t_embedding(t.unsqueeze(1).float()).unsqueeze(2)
        if prompt is not None:
            p = torch.cat([t, prompt], dim=-1)
        else:
            p = t
        out = self.model(xt, p)

        return out



class iTModel(nn.Module):
    def __init__(self):
        super(iTModel, self).__init__()
        from iTransformer import Model as iTrans
        from model_config import args
        cell = 48

        self.time_embedding = nn.Embedding(1000, cell)
        nn.init.constant_(self.time_embedding.weight, 0.)

        args.e_layers = 3
        args.pred_len = cell
        args.seq_len = cell
        # args.d_model = 256
        # args.d_ff = 2048
        self.model = iTrans(args)

        # input_dim = 9
        # dim = 256
        # self.input = nn.Sequential(
        #     nn.Linear(input_dim, dim),
        #     nn.Sigmoid(),
        #     nn.LayerNorm([dim]),
        #     nn.Linear(dim, input_dim)
        # )
        # nf = 9
        # dim = 64
        # self.input_prompt = nn.Sequential(
        #     nn.Linear(nf*5,dim*8),
        #     nn.ReLU(inplace=True),
        #     nn.Linear(dim*8,dim)
        # )


    def forward(self,x,t,prompt=None):
        nf = x.shape[2]
        t = self.time_embedding(t).unsqueeze(2)
        xt = x + t.repeat(1, 1, nf)

        # if prompt is not None:
        #     prompt = self.input_prompt(prompt)
        # else:
        #     p = torch.cat([xt,t], dim=-1)
        #     p = self.input_prompt2(p)

        out = self.model(xt, prompt)
        return out



class GdTransformer(nn.Module):
    def __init__(self):
        super(GdTransformer, self).__init__()
        from iTransformer import Model as iTrans
        from model_config import args
        cell = 48
        input_dim = 1 * 2
        dim = 256

        args.e_layers = 2
        args.pred_len = cell
        args.seq_len = cell
        args.d_model = 256
        args.d_ff = 2048
        self.model = iTrans(args)


        self.query = nn.Parameter(torch.ones(1, cell, input_dim))
        self.input = nn.Sequential(
            nn.Linear(input_dim,dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm([dim]),
            nn.Linear(dim,input_dim)
        )
        # self.input = selfAttention(dim_in=input_dim,dim_k=dim,dim_v=dim)

    def forward(self,feature):
        query = self.query.repeat(feature.shape[0],1,1)
        query = self.input(query)
        # b,t,f = feature.shape
        # feature = feature.reshape((b,t,f//20,20))
        # pos = self.query.repeat(feature.shape[0],1,1)

        out = self.model(query, feature)
        out = torch.sigmoid(out)
        return out

class CertaintyTransformer(nn.Module):
    def __init__(self):
        super(CertaintyTransformer, self).__init__()
        from iTransformer import Model as iTrans
        from model_config import args
        cell = 48
        input_dim = 9
        dim = 256

        args.e_layers = 2
        args.pred_len = cell
        args.seq_len = cell
        args.d_model = 256
        args.d_ff = 2048
        self.model = iTrans(args)


        self.query = nn.Parameter(torch.ones(1, cell, input_dim))
        self.input = nn.Sequential(
            nn.Linear(input_dim,dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm([dim]),
            nn.Linear(dim,input_dim)
        )
        # self.input = selfAttention(dim_in=input_dim,dim_k=dim,dim_v=dim)
        self.input_dim = input_dim

    def forward(self,feature):
        # query = self.query.repeat(feature.shape[0],1,1)

        b,t,f = feature.shape
        query = feature.reshape((b,t,self.input_dim,f//self.input_dim))
        query = query[:,:,:,1]
        query = self.input(query)

        out = self.model(query, feature)
        out = torch.sigmoid(out)
        return out


class CertaintyTimeMixer(nn.Module):
    def __init__(self):
        super(CertaintyTimeMixer, self).__init__()
        from TimeMixer import Model as TM
        from model_config import args
        cell = 48
        input_dim = 9
        dim = 256

        args.e_layers = 2
        args.pred_len = cell
        args.seq_len = cell
        args.d_model = 256
        args.d_ff = 1024
        args.enc_in = input_dim
        args.c_out = input_dim
        args.num_features = input_dim * 5

        self.model = TM(args)

        self.query = nn.Parameter(torch.ones(1, cell, input_dim))
        self.input = nn.Sequential(
            nn.Linear(input_dim,dim),
            nn.ReLU(inplace=True),
            nn.LayerNorm([dim]),
            nn.Linear(dim,input_dim)
        )
        # self.input = selfAttention(dim_in=input_dim,dim_k=dim,dim_v=dim)

    def forward(self,feature):
        query = self.query.repeat(feature.shape[0],1,1)
        query = self.input(query)
        # b,t,f = feature.shape
        # feature = feature.reshape((b,t,f//20,20))
        # pos = self.query.repeat(feature.shape[0],1,1)
        out = self.model(query, feature)
        out = torch.sigmoid(out)
        return out


class selfAttention2(nn.Module):
    # dim_in: int  # input dimension
    # dim_k: int   # key and query dimension
    # dim_v: int   # value dimension
    # num_heads: int  # number of heads, for each head, dim_* = dim_* // num_heads

    def __init__(self, dim_in, dim_k, dim_v, num_heads=8):
        super(selfAttention2, self).__init__()
        assert dim_k % num_heads == 0 and dim_v % num_heads == 0, "dim_k and dim_v must be multiple of num_heads"
        self.dim_in = dim_in
        self.dim_k = dim_k
        self.dim_v = dim_v
        self.num_heads = num_heads
        self.linear_q = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_k = nn.Linear(dim_in, dim_k, bias=False)
        self.linear_v = nn.Linear(dim_in, dim_v, bias=False)
        self._norm_fact = 1 / math.sqrt(dim_k // num_heads)
        self.out = nn.Linear(dim_v,dim_in)
        # self.dropout = nn.Dropout(p=0.1)

    def forward(self, x):
        # x: tensor of shape (batch, n, dim_in)
        batch, n, dim_in = x.shape
        assert dim_in == self.dim_in

        nh = self.num_heads
        dk = self.dim_k // nh  # dim_k of each head
        dv = self.dim_v // nh  # dim_v of each head

        q = self.linear_q(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        k = self.linear_k(x).reshape(batch, n, nh, dk).transpose(1, 2)  # (batch, nh, n, dk)
        v = self.linear_v(x).reshape(batch, n, nh, dv).transpose(1, 2)  # (batch, nh, n, dv)

        dist = torch.matmul(q, k.transpose(2, 3)) * self._norm_fact  # batch, nh, n, n
        dist = torch.softmax(dist, dim=-1)  # batch, nh, n, n

        att = torch.matmul(dist, v)  # batch, nh, n, dv
        att = att.transpose(1, 2).reshape(batch, n, self.dim_v)  # batch, n, dim_v
        att = self.out(att)
        return att

# class CertaintyTransformer(nn.Module):
#     def __init__(self):
#         super(CertaintyTransformer, self).__init__()
#         cell = 48
#         dim = 256
#         nf = 9
#         input_dim = nf*5
#
#         self.att1 = nn.Sequential(
#             selfAttention2(input_dim,dim,dim),
#             nn.LayerNorm([input_dim]),
#         )
#         self.att2 = nn.Sequential(
#             selfAttention2(input_dim, dim*2, dim*2),
#             nn.LayerNorm([input_dim]),
#         )
#         self.att3 = nn.Sequential(
#             selfAttention2(input_dim, dim, dim),
#             # nn.LayerNorm([input_dim]),
#         )
#         self.out = nn.Sequential(
#             nn.Linear(input_dim,dim),
#             nn.LayerNorm([dim]),
#             nn.Linear(dim,9)
#         )
#
#     def forward(self,feature):
#         y = self.att1(feature)
#         y = self.att2(y)+y
#         y = self.att3(y)+y
#         y = self.out(y)
#         out = torch.sigmoid(y)
#         return out



from layers.Transformer_EncDec import Encoder, EncoderLayer
from layers.SelfAttention_Family import FullAttention, AttentionLayer
class GdTransformer2(nn.Module):
    def __init__(self):
        super(GdTransformer2, self).__init__()
        from iTransformer import Model as iTrans
        from model_config import args as configs
        cell = 48
        self.length = 9
        self.query = nn.Parameter(torch.ones(1, cell, self.length*2))
        self.l1 = nn.Linear(self.length*13,configs.d_model)
        self.encoder = Encoder(
            [
                EncoderLayer(
                    AttentionLayer(
                        FullAttention(False, configs.factor, attention_dropout=configs.dropout,
                                      output_attention=configs.output_attention), configs.d_model, configs.n_heads),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation
                ) for _ in range(configs.e_layers)
            ],
            norm_layer=torch.nn.LayerNorm(configs.d_model)
        )

    def forward(self,feature):
        # query = self.query.repeat(feature.shape[0],1,1)
        # feature = torch.cat([query,feature],dim=-1)
        y = self.l1(feature)
        out,_ = self.encoder(y)
        out = torch.sigmoid(out[:,:,:self.length*2])
        return out

