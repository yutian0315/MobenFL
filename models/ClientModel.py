from torch import nn
import torch
import os.path
import torch.nn.functional as F
import math
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from utils import *
import sys
from progressbar import progressbar
import torch
import torch.nn as nn
import torchvision.models as models
from models.DigitModel import digitModel
from models.method import NPN
import torch.nn.functional as F
from models.baseline.resnet import *
# from opacus import PrivacyEngine

class DatasetSplit(Dataset):
    def __init__(self, dataset, idxs):
        self.dataset = dataset
        self.idxs = list(idxs)

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image, label = self.dataset[self.idxs[item]]
        return image, label


class Client(object):
    def __init__(self, net_client_model=None, idx=1, arg=None, dataset_train = None, dataset_test = None, idxs_train = None, idxs_test = None):
        self.idx = idx
        self.device = arg.device
        self.lr = arg.client_lr
        self.wd = arg.client_wd
        self.local_ep = arg.local_ep
        self.train_acc = 0
        self.train_loss = 0
        self.arg = arg
        self.best_model_weight = 0
        self.num_sample = len(idxs_train)
        # 初始化客户端模型=================
        if net_client_model:
            self.model = net_client_model
        else:
            self.model = self.Init_model(arg.client_model)
            if self.arg.method == "FedNP" or self.arg.method == "FedNPH":
                self.NPNmodel = NPN(self.model).to(self.device)
            # 训练之后更新之前的模型
            self.beforeTrainModel = self.Init_model(arg.client_model)

        # 客户端数据划分==================
        
        self.train_loader = DataLoader(DatasetSplit(dataset_train, idxs_train), batch_size=self.arg.batch_size, shuffle=True, num_workers=self.arg.num_workers, pin_memory=True, persistent_workers=True)
        self.test_loader = DataLoader(DatasetSplit(dataset_test, idxs_test), batch_size=self.arg.batch_size, shuffle=False, num_workers=self.arg.num_workers, pin_memory=False, persistent_workers=False)
        if self.arg.optimizer == "SGD":
            self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.lr, momentum=self.arg.momentum)
        elif self.arg.optimizer == "Adam":
             from models.strategy import WPOptim
             if self.arg.method == 'HarmoFL' or self.arg.method == "FedNPH":
                self.optimizer = WPOptim(params=self.model.parameters(), base_optimizer=torch.optim.Adam, lr=self.lr, alpha=0.05, weight_decay=self.wd)
             else:
                self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=self.wd)
            # self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(self.optimizer, T_0=10, T_mult=2, eta_min=1e-2)

        self.Init_Strategy()
        # 修改优化器
        # self.Update_Optimer()
        self.pred = None
        # self.criterion = nn.CrossEntropyLoss(weight=self.arg.class_weight.to(self.device), reduction='mean')
        self.criterion = nn.CrossEntropyLoss()
        self.final_preds = [] # 保存预测概率
        self.final_labels = []  #保持预测概率对应的标签
    def Init_model(self, model_name):
        if model_name == "Resnet18":
            if self.arg.method == "FedNP" or self.arg.method == "FedNPH":
                from models.method import FedNP_ResNet18
                return FedNP_ResNet18(self.arg.num_class).to(self.device)
            elif self.arg.method == "FedGH":
                from models.method import ResNet18_hidden
                return ResNet18_hidden(self.arg.num_class).to(self.device)
            elif self.arg.method == "MOON":
                from models.method import ContrastiveModelWrapper
                return ContrastiveModelWrapper(base_model=ResNet18(self.arg.num_class), use_proj_head=True, proj_dim=256).to(self.device)
            elif self.arg.method == "FedGPT":
                from models.method import ResNet_Prompt
                from models.strategy import FedGPT_Strategy
                self.Strategy = FedGPT_Strategy(self.arg)
                # FedGPT_args = self.Strategy()
                return ResNet_Prompt(self.Strategy.model_type, self.Strategy).to(self.device)
            elif self.arg.method == 'PraVFed':
                from models.method import PraVFed_ResNet
                return PraVFed_ResNet(self.arg.num_class).to(self.device)
            else:
                return ResNet18(self.arg.num_class).to(self.device)
        elif model_name == "Resnet34":
            return ResNet34(self.arg.num_class).to(self.device)
        elif model_name == "Resnet50":
            return ResNet50(self.arg.num_class).to(self.device)
        # elif model_name == "Resnet50":
        #     model = models.resnet50(weights=None)
        #     model.fc = nn.Linear(2048, self.arg.num_class)
        #     return model.to(self.device)
        elif model_name == "DigitModel":
            return digitModel(self.arg.num_class).to(self.device)
        elif model_name == "DenseNet121":
            from models.method import DenseNet
            # model = DenseNet(num_classes=self.arg.num_class)
            model = models.densenet121(pretrained=True)
            num_ftrs = model.classifier.in_features
            model.classifier = nn.Sequential(
                nn.Linear(num_ftrs, 256),
                nn.ReLU(),
                nn.Dropout(0.3),
                nn.Linear(256, self.arg.num_class)
            )
            return model.to(self.device)

    def Init_Strategy(self):
        if self.arg.method == "FedALA":
            from models.strategy import FedALA_Strategy
            self.Strategy = FedALA_Strategy(self.arg, self.train_loader, self.idx)
        elif self.arg.method == "ProxyFL":
            from models.strategy import ProxyFL_Strategy
            self.Strategy = ProxyFL_Strategy(self.arg, self.train_loader, self.model)
        elif self.arg.method == "GPFL":
            from models.strategy import GPFL_Strategy
            self.Strategy = GPFL_Strategy(self.arg, self.train_loader, self.model)
        elif self.arg.method == "PGFed":
            from models.strategy import PGFed_Strategy
            self.Strategy = PGFed_Strategy(self.arg, self.train_loader, self.model)
        elif self.arg.method == "FedDecorr":
            from models.strategy import FedDecorr_Strategy
            self.Strategy = FedDecorr_Strategy(self.arg, self.train_loader, self.model)
        elif self.arg.method == "MOON":
            from models.strategy import MOON_Strategy
            self.Strategy = MOON_Strategy(self.arg, self.train_loader, self.model)
        elif self.arg.method == "FedAu":
            from models.strategy import FedAu_Strategy
            self.Strategy = FedAu_Strategy(self.arg, self.train_loader, self.model)
        elif self.arg.method == "PraVFed":
            self.epsilon = 0.5
            from models.strategy import PraVFed_Strategy
            self.Strategy = PraVFed_Strategy(self.arg, self.train_loader, self.model)

   
    def train(self, server):
        if self.arg.method == "FedNP":
            return self.train_FedNP(server)
        elif self.arg.method == "ProxyFL":
            return self.train_ProxyFL(server)
        elif self.arg.method == "FedGH":
            return self.train_FedGH(server)
        elif self.arg.method == "FCCL":
            return self.train_FCCL(server)
        elif self.arg.method == "GPFL":
            return self.train_GPFL(server)
        elif self.arg.method == "PGFed":
            return self.train_PGFed(server)
        elif self.arg.method == "FedDecorr":
            return self.train_FedDecorr(server)
        elif self.arg.method == "MOON":
            return self.train_MOON(server)
        elif self.arg.method == "FedAu":
            return self.train_FedAu(server)
        elif self.arg.method == "HarmoFL":
            return self.train_HarmoFL(server)
        elif self.arg.method == "PraVFed":
            return self.train_PraVFed(server)
        elif self.arg.method == "FedNPH":
            return self.train_FedNPH(server)
        else:
            return self.train_all(server)
    def train_all(self, server):
        self.model.train()
        for iter in range(self.local_ep):
            len_batch = len(self.train_loader)
            train_bar = tqdm(self.train_loader, desc=prGreen(f"local_ep {iter+1}, client {self.idx+1}"), colour='cyan')
            train_accs = []
            train_loss = []
            for images, labels in train_bar:
                images, labels = images.to(self.device), labels.to(self.device)
                self.optimizer.zero_grad()
                #---------forward prop-------------
                pred = self.model(images)
                self.pred = pred
                loss = self.criterion(pred, labels)
                # FedProx
                if self.arg.method == "FedProx":
                    loss = self.FedProx(loss, 0.01, server)
                train_acc = calculate_accuracy(pred, labels)
                train_accs.append(train_acc)
                # if self.arg.method == "HarmoFL":
                #     loss.backward() # 1g
                #     wp_loss = server.Strategy.WPOptim(self.model, images, labels) # 2g
                #     # self.optimizer.zero_grad()
                #     wp_loss.backward() # 0.8g
                #     self.optimizer.step()
                loss.backward()
                self.optimizer.step()
                train_loss.append(loss)
                train_bar.set_postfix({'train_Acc': (sum(train_accs) / len(train_accs)).item() })
                # del wp_loss
                # torch.cuda.empty_cache()
            #客户端当前轮次的训练集acc

            self.train_acc = (sum(train_accs)*1.0 / len(train_accs)).item()
            self.train_loss = (sum(train_loss)*1.0 / len(train_loss)).item()
        self.beforeTrainModel.load_state_dict(self.model.state_dict())
        return self.model.state_dict()
 

    def update_model(self, weight, stop, counter):
        if stop:
            # 如果早停则加载之前最好的模型
            self.model.load_state_dict(self.best_model_weight)
        else:
            # 如果没有早停则加载正常聚合模型
            self.model.load_state_dict(weight)
            if counter == 0:
                # 如果早停状态刷新，则重置最好模型
                self.best_model_weight = weight

    def evaluate(self):
        self.model.eval()
        batch_acc_test = []
        # preds = [] # 保存预测概率
        # preds_labels = [] #保持预测概率对应的标签
        with torch.no_grad():
            len_batch = len(self.test_loader)
            for images, labels in self.test_loader:
                images, labels = images.to(self.device), labels.to(self.device)
                # ---------forward prop-------------
                if self.arg.method in ("FedNP", "FedGH", "FedNPH"):
                    pred, _ = self.model(images)
                else:
                    pred = self.model(images)
                #保持结果
                self.final_preds.append(pred)
                self.final_labels.append(labels)

                #计算ACC
                acc = calculate_accuracy(pred, labels)
                batch_acc_test.append(acc.item())

        return sum(batch_acc_test)/len(batch_acc_test)

    def calc_metric(self):
        #将列表里面的tensor拼接
        self.final_preds = torch.cat(self.final_preds, dim=0)
        self.final_labels = torch.cat(self.final_labels, dim=0)

        #计算指标
        acc = calculate_accuracy(self.final_preds, self.final_labels)
        auc = multiclass_auc(self.final_preds, torch.nn.functional.one_hot(self.final_labels))
        precision = multiclass_precision(self.final_preds.cpu(), self.final_labels.cpu())
        recall = multiclass_recall(self.final_preds.cpu(), self.final_labels.cpu())
        f1 = multiclass_f1(self.final_preds.cpu(), self.final_labels.cpu())

        return [acc, auc, precision, recall, f1]


    def save_model(self, PATH='./checkpoint'):
        state = {}
        state['model_state'] = self.model.state_dict()
        state['optimizer'] = self.optimizer.state_dict()
        # state['data'] = self.data
        state['pred'] = self.final_preds
        state['label'] = self.final_labels
        torch.save(state, os.path.join(PATH, f'ClientResult_{self.idx}'))