import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F 
import mne
from mne.datasets import eegbci 

test_raw = eegbci.load_data(3,[4,8,12])#list
#print("test_raw.shape: ",len(test_raw))
test_raw = mne.io.concatenate_raws([mne.io.read_raw_edf(f,preload = True) for f in test_raw])
#print("test_raw.shape: object of mne.raw")

test_raw.filter(1.0,40)

new_names = {ch: ch.strip('.').upper().replace('FP','Fp').replace('Z','z') for ch in test_raw.ch_names}
test_raw.rename_channels(new_names)
test_raw.set_montage('colin27_1005')
events,event_id = mne.events_from_annotations(test_raw)
event_id = {'T1':event_id['T1'],'T2':event_id['T2']}
#print("events:",events," ","event_id:",event_id)#还没过滤：{'T1':2,'T2':3}

epochs = mne.Epochs(test_raw,events,event_id,-0.2,0.8,preload=True)
#print("epochs.shape: ",len(epochs.ch_names),len(epochs),epochs.times)
'''
64 len(epochs)=45=3*runs dt=0.125 totally 161[t,t+0.125]
'''
Y_test = epochs.events[:,2]-epochs.event_id['T1']
#print("Y_test.shape: ",Y_test.shape)#tensor in torch/np have no attribute:shape() but shape
#(45,)that's the label of trails
#print("gap is:",epochs.events[1,0]-epochs.events[0,0])
#1e-3
test_raw  = epochs.get_data()
#print("test_raw.shape: ",test_raw.shape)
#epochs:45,64,(dt)*161
#(45,64,161)

class BCICNN2D(nn.Module):
    def __init__(self,channels,time_points):
        super(BCICNN2D,self). __init__()

        self.conv_time = nn.Conv2d(1,8,kernel_size=(1,5),padding = (0,2))#how to set padding
        self.conv_spatial = nn.Conv2d(8,16,kernel_size=(64,1))

        self.dropout = nn.Dropout(0.25)
        self.pool = nn.AvgPool2d((1,4))
        self.flatten_size = 16*int(time_points//4)
        self.fc = nn.Linear(self.flatten_size,2)

    def forward(self,x):
        x = x.unsqueeze(1)

        x = self.conv_time(x)
        x = F.relu(x)
        x = self.conv_spatial(x)
        x = self.pool(x)

        x = x.view(x.size(0),-1)
        x = self.dropout(x)
        x = self.fc(x)

        return x
    
Y = torch.tensor(Y_test,dtype = torch.long)
#print("Y:",Y.size())#[45]
X_tensor = torch.tensor(test_raw,dtype = torch.float32)
#print("X_tensor:",X_tensor.size)

mean = torch.tensor(np.load("mean.npy"),dtype = torch.float32)
std = torch.tensor(np.load("std.npy"),dtype = torch.float32)
#print("mean:",mean,"    ","std:",std)
#tensor(5....1e-06)and so on

#X = X_tensor.permute(1,0,2).reshape(64,-1)


model = BCICNN2D(64,161)
model.load_state_dict(torch.load("bci_brain_four.pth"))

dt = 0.125
freq = 160
stride = int(dt*freq)
correct = 0
total = 0
win = 161

#print("run1")
model.eval()
for i in range(X_tensor.size(0)):
    label = Y[i]
    #print("run2: ",i)
    #print(start," ")
    for start in range(0,X_tensor.size(2)-win+1,stride):
        #print("run3:",start)
        X_real_time = X_tensor[i]
        X_real_time = X_real_time[:,start:start+160]#[0,160]?noy[0,161]?
        X_real_time=X_real_time.unsqueeze(0)   
        X_real_time = (X_real_time-mean)/std
        with torch.no_grad():
            _,pre = torch.max(model(X_real_time),1)
            correct += (pre==label)
        total += 1  

#print(total)#0?
        
#print(X_real_time.size())#(1,64,161)
print((correct.item())/total*100,"%")
