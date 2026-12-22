import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

class UMRL(nn.Module): 
    def __init__(self, configs):
        super(UMRL, self).__init__()
        self.food_individual = configs.food_individual
        self.breakfast = configs.breakfast
        self.lunch = configs.lunch
        self.supper = configs.supper
        self.meal_num = [self.breakfast, self.lunch, self.supper].count(1)
        print("number of meals",self.meal_num)

        if self.food_individual:
            self.food_linear = nn.ModuleList()
            for i in range(self.meal_num):
                self.food_linear.append(nn.Linear(512, 1))
        else:
            self.food_linear = nn.Linear(512, 1)

    def forward(self, x):

        meal_list = []
        for i in range(self.meal_num):
            meal_list.append(x[:, :, i*512: (i+1)*512])

        output = torch.zeros([x.size(0), x.size(1), self.meal_num],dtype=x.dtype).to(x.device)

        
        if self.food_individual: 
            for i in range(self.meal_num):       
                output[:,:,i:i+1] = self.food_linear[i](meal_list[i])

        else:
            for i in range(self.meal_num):     
                output[:,:,i:i+1] = self.food_linear(meal_list[i])
        return output


class early_fusion_UMRL(nn.Module):
    def __init__(self, configs):
        super(early_fusion_UMRL, self).__init__()
        self.breakfast = configs.breakfast
        self.lunch = configs.lunch
        self.supper = configs.supper
        self.meal_num = [self.breakfast, self.lunch, self.supper].count(1)
        print("number of meals",self.meal_num)


        self.food_img_linear = nn.Linear(512, 1)
        self.food_txt_linear = nn.Linear(512, 1)

    def forward(self, x):

        img_meal_list = []
        for i in range(self.meal_num, self.meal_num * 2):
            img_meal_list.append(x[:, :, i*512: (i+1)*512])

        txt_meal_list = []
        for i in range(self.meal_num):
            txt_meal_list.append(x[:, :, i*512: (i+1)*512])

        img_output = torch.zeros([x.size(0), x.size(1), self.meal_num],dtype=x.dtype).to(x.device)
        txt_output = torch.zeros([x.size(0), x.size(1), self.meal_num],dtype=x.dtype).to(x.device)
        

        for i in range(self.meal_num):       
            img_output[:,:,i:i+1] = self.food_img_linear(img_meal_list[i])  
        for i in range(self.meal_num):     
            txt_output[:,:,i:i+1] = self.food_txt_linear(txt_meal_list[i])

        output = 0.5 * img_output + 0.5 * txt_output
        return output


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len = 5000):
        super().__init__()
        position = torch.arange(max_len).unsqueeze(-1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(max_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)
    def forward(self, x):
        x = x + self.pe[:x.size(1)]
        return x 


class Meal2WeightAttention(nn.Module):
    def __init__(self, d_model):
        super(Meal2WeightAttention, self).__init__()
        self.d_model = d_model
        self.depth = 128
        self.query = nn.Linear(self.d_model - 1, self.depth)
        self.key = nn.Linear(1, self.d_model - 1)
        self.value = nn.Linear(self.d_model - 1, self.depth)

    def forward(self, x):
        weight = x[: ,: , -1].unsqueeze(-1)
        meal = x[:, :, :-1]

        Q = self.query(meal).permute(0,2,1)
        K = self.key(weight).permute(0,2,1)
        V = self.value(meal)

        score = torch.matmul(Q, K.transpose(-2, -1)) / (self.d_model ** 0.5)
        attn_weight = F.softmax(score, dim = -1)

        output = V @ attn_weight
        return output


class LearningLayer(nn.Module):
    def __init__(self, d_model, input_len, output_len):
        super(LearningLayer, self).__init__()
        self.d_model = d_model
        self.input_len = input_len
        self.output_len = output_len 
        if self.input_len == 3 or self.input_len == 6 or self.input_len == 7:
            self.dep = int(1536 * math.sqrt(self.input_len + 1))
        else:
            self.dep = int(1024 * math.sqrt(self.input_len))
        self.m2w = Meal2WeightAttention(self.d_model)
        self.w2w = nn.Sequential(
            nn.Linear(1, self.dep),
            nn.ReLU(),
            nn.Linear(self.dep, 1)
        )
        self.norm = nn.LayerNorm(self.d_model-1)
        self.gru = nn.GRU(self.input_len, self.dep)
        self.fc = nn.Linear(self.dep, self.output_len)

    def forward(self, x):
        a = self.norm(self.m2w(x))
        weight = x[:, :, -1:]
        weight_pred = self.w2w(weight)
        combine = torch.cat([a,weight_pred], dim=-1)
        h,_ = self.gru(combine.permute(0,2,1))
        h = self.fc(h).permute(0,2,1)
        return h


class Model(nn.Module):
    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.features = configs.features
        self.image = configs.image
        self.text = configs.text
        self.fusion = configs.fusion

        self.d_model = 4
        self.embed_dim = 512
        self.time_pe = PositionalEncoding(self.d_model)

        self.layers = LearningLayer(self.d_model, self.seq_len, self.pred_len)
        self.fc = nn.Linear(self.d_model, 1)
        if ((self.features == "M" and self.image) or (self.features == "M" and self.text)) and self.fusion!="early":
            self.food_mapping = UMRL(configs)
        if self.features == "M" and self.image and self.text and self.fusion == "early":
            self.food_mapping = early_fusion_UMRL(configs)

    def forward(self, x):
        diet = x[:, :, :-1]
        weight = x[:, :, -1:]
        seq_last = weight[:, -1:, :].detach()
        if (self.features == "M" and self.image) or (self.features == "M" and self.text):
            food_output = self.food_mapping(x)
            weight = torch.cat((food_output, weight), axis=2)
        
        x = weight
        x_pe = self.time_pe(x)
        
        pred = self.layers(x_pe)    

        pred = pred[:, :, -1:]
        output = pred

        output[:, 0, :] = output[:, 0, :] + seq_last[:,-1,:]
        for i in range(1, self.pred_len):
            output[:, i, :] = output[:, i-1, :] + output[:, i, :]
    
        return output
