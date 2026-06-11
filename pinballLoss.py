import torch


class PinballLoss():
    def __init__(self, quantile=0.10, reduction='none'):
        self.quantile = quantile
        assert 0 < self.quantile
        assert self.quantile < 1
        self.reduction = reduction

    def __call__(self, output, target):
        assert output.shape == target.shape
        loss = torch.zeros_like(target, dtype=torch.float)
        error = output - target
        smaller_index = error < 0
        bigger_index = 0 < error
        loss[smaller_index] = self.quantile * (abs(error)[smaller_index])
        loss[bigger_index] = (1 - self.quantile) * (abs(error)[bigger_index])

        if self.reduction == 'sum':
            loss = loss.sum()
        if self.reduction == 'mean':
            loss = loss.mean()

        return loss

class ALLPinballLoss():
    def __init__(self, reduction='mean'):
        self.reduction = reduction
        self.loss = []
        # for i in range(1,20,1):
        #     self.loss.append(PinballLoss(quantile=i*0.05,reduction=self.reduction))

        for i in range(1,10,1):
            self.loss.append(PinballLoss(quantile=i*0.05,reduction=self.reduction))

        for i in range(11,20,1):
            self.loss.append(PinballLoss(quantile=i*0.05,reduction=self.reduction))

    def __call__(self, output, target):
        loss = torch.zeros(size=(len(self.loss),), dtype=torch.float, device=output.device)
        for i in range(len(self.loss)):
            # 正确索引 output 的第 i 个分位数：output[..., i]
            loss[i] = self.loss[i](output[..., i], target[..., i])  # 现在形状匹配
        # 非交叉约束部分保持不变
        temp = torch.zeros_like(output[0])
        for i in range(1, len(self.loss)):
            loss[i] += torch.relu(output[..., i - 1] - output[..., i]).mean()  # 使用 output[..., i] 索引
        if self.reduction == 'sum':
            loss = loss.sum()
        elif self.reduction == 'mean':
            loss = loss.mean()
        return loss


class MleLoss():
    def __init__(self, reduction='mean'):
        self.reduction = reduction

    def __call__(self, output, target):
        index_m = torch.Tensor([i*2 for i in range(output.shape[2]//2)]).long()
        index_v = torch.Tensor([i*2+1 for i in range(output.shape[2] // 2)]).long()
        non_zero = target!=0
        loss = (output[:,:,index_m][non_zero] - target[non_zero])**2 / (2*output[:,:,index_v][non_zero]**2) + torch.log(output[:,:,index_v][non_zero]+1e-5)

        if self.reduction == 'sum':
            loss = loss.sum()
        if self.reduction == 'mean':
            loss = loss.mean()

        loss += (output[:,:,index_v][non_zero]).mean() * 10 - (output[:,:,index_m][non_zero] - output[:,:,index_v][non_zero]).mean()

        return loss


class GmmLoss_old():
    def __init__(self, reduction='mean'):
        self.reduction = reduction

    def __call__(self, outputs, target):
        # loss = torch.zeros(size=(len(output.shape[-2]),), dtype=torch.float)

        temp = [x[:,:,-1].reshape((x.shape[0],x.shape[1],1)) for x in outputs]
        temp = torch.cat(temp,dim=-1)
        temp = torch.nn.functional.softmax(temp,dim=2)
        loss = None
        for i in range(len(outputs)):
            output = outputs[i]
            pis = temp[:, :, i]
            mus = output[:, :, 0]
            sigmas = output[:, :, 1]
            gaussians = pis * (1 / (sigmas * torch.sqrt(torch.tensor(2 * torch.pi)))) * \
                        torch.exp(-(target - mus)**2/(2 * sigmas**2))
            if loss is None:
                loss = gaussians
            else:
                loss = gaussians + loss
        loss = -torch.log(loss+1e-5)
        # pi * norm.pdf(x, mu, sigma)
        if self.reduction == 'sum':
            loss = loss.sum()
        if self.reduction == 'mean':
            loss = loss.mean()
        return loss

class GmmLoss():
    def __init__(self, reduction='mean'):
        self.reduction = reduction

    def __call__(self, outputs, target):
        # loss = torch.zeros(size=(len(output.shape[-2]),), dtype=torch.float)

        temp = [x[:,:,-1].reshape((x.shape[0],x.shape[1],1)) for x in outputs]
        temp = torch.cat(temp,dim=-1)
        temp = torch.nn.functional.softmax(temp,dim=2)
        loss = 0
        for i in range(len(outputs)):
            output = outputs[i]
            pis = temp[:, :, i]
            mus = output[:, :, 0]
            sigmas = output[:, :, 1]
            loss += (target-mus)**2 / (2* sigmas**2) + torch.log(sigmas+1e-5) - torch.log(pis)

        # pi * norm.pdf(x, mu, sigma)
        if self.reduction == 'sum':
            loss = loss.sum()
        if self.reduction == 'mean':
            loss = loss.mean()
        return loss

'''
## Plot loss function
y = torch.tensor(np.arange(1000), dtype=torch.float)/10.
t = torch.tensor(np.ones(1000), dtype=torch.float) * 50

criterion = PinballLoss(quantile=0.05)
error, loss = criterion(y, t)
import matplotlib.pyplot as plt
plt.scatter(error, loss)
'''

'''
## Usage
from pinball_loss import PinballLoss
...
￼criterion = PinballLoss(quantile=0.05) # just like nn.MSELoss()
...
loss = criterion(output, target, reduction='sum')
'''