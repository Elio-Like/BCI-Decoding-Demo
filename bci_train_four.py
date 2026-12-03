import mne
from mne.datasets import eegbci
import torch
import torch.nn as nn 
import torch.optim as optim
import numpy as np 
import torch.nn.functional as F#what is this
seed=1982
torch.manual_seed(seed)
print(seed)
'''
when seed==0,accuracy==86%
when seed==1,accuracy==86%
when seed==1000,accuracy==86%
when seed==19491101,accuracy==84%
when seed==1982,accuraccy==80%
'''

raw_fnames = eegbci.load_data(9,[4,8,12])+eegbci.load_data(1,[4,8,12])
raw = mne.io.concatenate_raws([mne.io.read_raw_edf(f,preload=True) for f in raw_fnames])
#preload accompolished

# 1. 定义一个清洗规则：去掉所有点号，统一大小写
new_names = {ch: ch.strip('.').upper().replace('FP', 'Fp').replace('Z', 'z') for ch in raw.ch_names}
# 2. 应用清洗规则
raw.rename_channels(new_names)#may i should learn this coding standard
# 3. 换用新的官方蒙太奇名字
raw.set_montage('colin27_1005')
#strange codes
raw.filter(1.0,40)
#preprocessed finished

events,event_id = mne.events_from_annotations(raw)
event_id = {'T1':event_id['T1'],'T2':event_id['T2']}
epochs = mne.Epochs(raw,events,event_id,tmin = -0.2,tmax = 0.8,preload = True)
#seperated and linkup.This step is to seperate the huge datasets so that calculation can be easier

X_raw = epochs.get_data()#get raw data.And what is X_raw looks like?
Y_raw = epochs.events[:,2]-event_id['T1']
#make a val equal to the shape of the data(List)
#change the val and the shape of raw will be changed too
#define Y_raw as the true answers(T1 is the standard like origin points)

#X_flat = X_raw.reshape(X_raw.shape[0],-1)#reshape 方法 It will destory the association between channels and the unque of them
#turn into the format for linear
#but we should use it anymore
X_tensor = torch.tensor(X_raw,dtype = torch.float32)#input:dtype = torch.float32
Y_tensor = torch.tensor(Y_raw,dtype=torch.long)
#use method tensor to turn those list into tensor to use pytorch

idx = torch.randperm(len(X_tensor))
X_tensor = X_tensor[idx]
Y_tensor = Y_tensor[idx]

split_idx = int(len(X_tensor)*0.8)
X_train,X_test = X_tensor[:split_idx],X_tensor[split_idx:]
Y_train,Y_test = Y_tensor[:split_idx],Y_tensor[split_idx:]
#divide the data into two groups :train and test
'''
start to build up BCINet
'''

class BCICNN2D(nn.Module):
    def __init__(self, channels, time_points):
        super(BCICNN2D, self).__init__()
        
        F1 = 8    # 时间滤波器数量
        F2 = 16   # 空间滤波器数量

        # ① 时间卷积：kernel (1,5)，只沿时间，电极数不变
        self.conv_time = nn.Conv2d(1, F1, kernel_size=(1, 5), padding=(0, 2))

        # ② 空间卷积：kernel (64,1)，一次看全部电极，电极数压缩成 1
        self.conv_spatial = nn.Conv2d(F1, F2, kernel_size=(channels, 1))

        self.pool = nn.AvgPool2d((1, 4))   # 沿时间池化 4 倍
        self.dropout = nn.Dropout(0.25)
        
        self.flatten_size = F2*(time_points//4)

        # 全连接层
        self.fc = nn.Linear(self.flatten_size, 2)

    def forward(self, x):
        # 此时 x 的形状是: [Batch_Size, 64, 161]
        
        # 【致命一步】：增加“通道”维度，把三维变成四维
        # 变成 [Batch_Size, 1, 64, 161]，这就变成了一张标准的2D图像喵！
        x = x.unsqueeze(1) 
        
        x = self.conv_time(x)           # [Batch, 16, 64, 161]
        x = F.relu(x)               # 负数变0
        x = self.conv_spatial(x)
        x = self.pool(x)            # [Batch, 16, 32, 80]
        
        # 展平
        x = x.view(x.size(0), -1)   # [Batch, 40960]
        
        x = self.dropout(x)

        x = self.fc(x)              # [Batch, 2]
        return x

#model = BCINet(X_train.shape[1])#How is the channels?
model = BCICNN2D(channels = 64,time_points = X_raw.shape[2])
criterion = nn.CrossEntropyLoss()#key word value without val
optimizer = optim.Adam(model.parameters(),lr = 0.001,weight_decay=1e-4)#what is parameters?
#define some methods
#then process the train data to speed up
# 计算训练集的均值和标准差
mean = X_train.mean()
std = X_train.std()
# 标准化
X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
np.save("mean.npy",mean.numpy())
np.save("std.npy",std.numpy())

#But why?Initially X_train is a split of tensor and looks like time*channels.What will happends when it is mean()ed and std()ed

for epoch in range(50):
    optimizer.zero_grad()
    #part one is the last part of last epoch 
    outputs = model(X_train)#this is for the function __call__.When the name of object is calledd it will instead call __call__
    loss = criterion(outputs,Y_train)
    #part two is to caculate the difference of pre and true
    loss.backward()
    optimizer.step()#optimizer is Adam(train)
    #part three is to caculate how much duty each neurion should carry and the let the optimiaer change the by method step

torch.save(model.state_dict(), "bci_brain_four.pth")