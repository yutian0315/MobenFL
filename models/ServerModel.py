import copy
import math

import torch
from torch import nn
import torch.nn.functional as F
# import torch_geometric as tg

from utils import *
from models.baseline.resnet import *
import os
import torchvision.models as models
from models.DigitModel import digitModel
# class ResNet18(nn.Module):
#     def __init__(self, num_classes):
#         super(ResNet18, self).__init__()
#         # 加载预训练的ResNet-18模型，并去掉最后一层全连接层
#         resnet18 = models.resnet18(pretrained=False)
#         self.features = nn.Sequential(*list(resnet18.children())[:-1])
#         # 添加一个新的全连接层，将输出特征映射到类别数
#         self.fc = nn.Linear(512, num_classes)
#
#     def forward(self, x):
#         x = self.features(x)
#         x = x.view(x.size(0), -1)
#         x = self.fc(x)
#         return x

class Server(object):
    def __init__(self, arg):
        # self.server_model_weight = DigitModel(arg.num_class).to(device).state_dict()
        # self.server_model = ResNet18(arg.num_class).to(arg.device)
        self.best_acc = 0
        self.best_loss = 999
        self.epoch = 0
        self.counter = 0
        self.MaxEpoch = arg.MaxEpoch
        self.stop = False
        self.best_model = 0
        self.arg = arg
        self.device = arg.device
        self.server_model = self.Init_model(arg.client_model)
        self.beforeTrainModel = copy.deepcopy(self.server_model) # 保存上一轮的全局模型权重
        # 对于不同方法初始化参数
        self.Init_Param()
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
                self.FedGPT_args = FedGPT_Strategy(self.arg)
                return ResNet_Prompt(self.FedGPT_args.model_type, self.FedGPT_args).to(self.device)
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
        #     model = models.resnet50(pretrained=False)
        #     model.fc = nn.Linear(2048, self.arg.num_class)
        #     return model.to(self.arg.device)
        elif model_name == "DigitModel":
            return digitModel(self.arg.num_class).to(self.arg.device)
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
    def Init_Param(self):
        if self.arg.method == "FedNP" or self.arg.method == "FedNPH":
            self.cavities = [(torch.zeros(self.arg.num_client).cuda(), torch.ones(self.arg.num_client).cuda() / (self.arg.num_client - 1)) for i in range(self.arg.num_client)]
            self.client_mu = []
            self.clients_sigma = []
        elif self.arg.method == "RFLM":
            from models.strategy import RFLM_Strategy
            self.Strategy = RFLM_Strategy(self.arg)
            self.A = torch.rand(self.arg.num_client, self.arg.num_client).to(self.arg.device)
        # elif self.arg.method == "HarmoFL":
        #     from models.strategy import HarmoFL_Strategy
        #     self.Strategy = HarmoFL_Strategy(self.arg)
        elif self.arg.method == "FedGH":
            from models.strategy import FedGH_Strategy
            self.client_hidden = []
            self.Strategy = FedGH_Strategy(self.arg,512)
        elif self.arg.method == "FCCL":
            from models.strategy import FCCL_Strategy
            self.Strategy = FCCL_Strategy(self.arg)
        elif self.arg.method == "PGFed":
            self.mean_grad = None
            self.convex_comb_grad = None
            self.mu = 0.1
            self.momentum = 0.0
            self.alpha_mat = (torch.ones((self.arg.num_client, self.arg.num_client)) / self.arg.num_client).to(self.arg.device)
            self.loss_minuses = {}
        elif self.arg.method == "TurboSVM":
            from models.strategy import TurboSVM_Strategy
            self.Strategy = TurboSVM_Strategy(self.arg, None, self.server_model)
        elif self.arg.method == "FedGPT":
            from models.strategy import FedGPT_Strategy
            self.Strategy = FedGPT_Strategy(self.arg)
        elif self.arg.method == "PraVFed":
            from models.strategy import PraVFed_Strategy
            self.Strategy = PraVFed_Strategy(self.arg, None, self.server_model)

    def FedBN(self, server_model, client_models, client_num):
        client_weights = [1/client_num for i in range(client_num)]
        for key in server_model.keys():
            if 'bn' not in key:
                temp = torch.zeros_like(server_model[key], dtype=torch.float32)
                for client_idx in range(client_num):
                    cur_client = client_models[client_idx]
                    temp += client_weights[client_idx] * cur_client[key]
                server_model[key].data.copy_(temp)
                for client_idx in range(client_num):
                    client_models[client_idx][key].data.copy_(server_model[key])
        self.server_model.load_state_dict(server_model)
        return server_model, client_models
    def FedAvg(self, w):
        # W为客户端参数list
        w_avg = copy.deepcopy(w[0])
        for k in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w))
        self.server_model.load_state_dict(w_avg)
        return w_avg

    def Avg(self, w):
        # W为客户端参数list
        w_avg = copy.deepcopy(w[0])
        for k in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w))

        return w_avg
    
    def aggregate_encrypted_params(self, encrypted_params_list):
        """同态加权平均（FedAvg）"""
        num_clients = len(encrypted_params_list)
        avg_params = []
        
        # 逐层聚合参数
        for layer_idx in range(len(encrypted_params_list[0])):
            # 初始化累加器（复制第一客户端的加密参数）
            layer_sum = encrypted_params_list[0][layer_idx].copy()
            
            # 累加其他客户端的参数
            for client_idx in range(1, num_clients):
                layer_sum += encrypted_params_list[client_idx][layer_idx]
            
            # 计算平均值（同态乘常数）
            layer_avg = layer_sum * (1.0 / num_clients)
            avg_params.append(layer_avg)
        
        return avg_params


    def FedCD(self, client_weight, client_list):

        w_diff = torch.tensor(0., device=self.arg.device)
        pop_idx = 0
        Max_diff = torch.tensor(-9999, device=self.arg.device)
        for idx, cur_client in enumerate(client_list):
            for w, w_t in zip(self.server_model.parameters(), cur_client.beforeTrainModel.parameters()):
                w_diff += torch.pow(torch.norm(w - w_t), 2)
            if w_diff > Max_diff:
                Max_diff = w_diff
                w_diff = torch.tensor(0., device=self.arg.device)
                pop_idx = idx
        client_weight.pop(pop_idx)

        # 剩下的模型进行聚合
        return self.FedAvg(client_weight)

    def FLOP(self, client_weight, client_list):
        Split_layer = "features.7"
        w_avg = copy.deepcopy(client_weight[0])
        for k in w_avg.keys():
            # 到分裂层就不聚合模型权重
            if Split_layer in k: break
            for i in range(1, len(client_weight)):
                w_avg[k] += client_weight[i][k]
            # 层聚合
            w_avg[k] = torch.div(w_avg[k], len(client_weight))
            # 层加载
            for i in range(len(client_weight)):
                client_weight[i][k] = w_avg[k]

        return client_weight

    def FedNP(self, w):
        from models.strategy import merge_ep_prior_and_get_cavity
        # W为客户端参数list
        w_avg = copy.deepcopy(w[0])
        for k in w_avg.keys():
            for i in range(1, len(w)):
                w_avg[k] += w[i][k]
            w_avg[k] = torch.div(w_avg[k], len(w))
        self.server_model.load_state_dict(w_avg)
        _, _, self.cavities = merge_ep_prior_and_get_cavity(self.client_mu, self.clients_sigma)
        return w_avg


    def RFLM(self, w_client, client_list):
        """
        https://github.com/baofengguat/RFLM-project/tree/master
        """
        sum_value = []
        for id in range(len(client_list)):
            cur_client = client_list[id]
            cur_client.model.load_state_dict(w_client[id])
            # 在生成的数据集上跑?
            sum_value.append(self.Strategy.client_value(cur_client.model, cur_client.train_loader))

        value_metrix = self.Strategy.information_merge(sum_value)

        A = torch.rand(self.arg.num_client, self.arg.num_client)
        personalized_model = self.Strategy.graph_common(w_client, A, value_metrix)
        w_glob_client = self.Strategy.read_out(personalized_model)

        return w_glob_client

    def FedALA(self, w_client, client_list):
        #  先使用FedAvg进行聚合，再根据聚合后的全局模型进行个性化联邦学习
        global_dict = self.FedAvg(w_client)
        self.server_model.load_state_dict(global_dict)
        w_client = []
        for cur_client in client_list:
            # old = cur_client.model.state_dict()
            client_personnal_model = cur_client.Strategy.adaptive_local_aggregation(cur_client.model, self.server_model)
            # new = client_personnal_model
            # for key in old:
            #     is_same = torch.equal(old[key], new[key])
            w_client.append(client_personnal_model)

        return w_client

    def ProxyFL(self, w_client, client_list):

        for idx in range(self.arg.num_client):
            receive_idx = (idx + 1) % self.arg.num_client
            cur_proxy_state_dict = client_list[idx].Strategy.proxy_model.state_dict()
            client_list[receive_idx].Strategy.proxy_model.load_state_dict(cur_proxy_state_dict)

        return None

    def FedGH(self, w_client, client_list):

        cls_fc_param = self.Strategy.train_head_cls(self.client_hidden)
        for cur_client in client_list:
            # cur_client.model.fc.load_state_dict(cls_fc_param)
            fc_weight = cls_fc_param['fc.weight']
            fc_bias = cls_fc_param['fc.bias']
            cur_client.model.fc.weight.data.copy_(fc_weight)
            cur_client.model.fc.bias.data.copy_(fc_bias)
        # 清理缓存数据
        self.client_hidden = []
        return None
    def FCCL(self, w_client, client_list):
        self.Strategy.col_update(client_list)
        for cur_client in client_list:
            w_client.append(cur_client.model.state_dict())
        w_glob_client = self.FedAvg(w_client)
        for cur_client in client_list:
            cur_client.model.load_state_dict(w_glob_client)
        return None

    def GPFL(self, w_client, client_list):
        # 聚合GCE, Cov
        GCE_dicts = []
        CoV_dicts = []
        feature_extractor = []
        for cur_client in client_list:
            GCE_dicts.append(cur_client.Strategy.GCE.state_dict())
            CoV_dicts.append(cur_client.Strategy.CoV.state_dict())
            feature_extractor.append(cur_client.model._features.state_dict())
        global_GCE = self.Avg(GCE_dicts)
        global_CoV = self.Avg(CoV_dicts)
        global_feature_extractor = self.Avg(feature_extractor)
        temp_GCE = copy.deepcopy(client_list[0].Strategy.GCE)
        temp_CoV = copy.deepcopy(client_list[0].Strategy.CoV)
        temp_GCE.load_state_dict(global_GCE)
        temp_CoV.load_state_dict(global_CoV)
        for cur_client in client_list:
            cur_client.Strategy.set_GCE(temp_GCE)
            cur_client.Strategy.set_CoV(temp_CoV)
            cur_client.model._features.load_state_dict(global_feature_extractor)
        return None

    def PGFed(self, w_client, client_list):

        # 正常的FedAvg的聚合
        w_global = self.Avg(w_client)
        self.server_model.load_state_dict(w_global)

        # mu=0.1 进行上一次模型的聚合
        w = self.mu * (1 / len(client_list)) # 加权权重
        self.mean_grad = copy.deepcopy(client_list[0].beforeTrainModel)
        for p_m in self.mean_grad.parameters():
            p_m.data.zero_()
        for cur_client in client_list:
            cur_client.loss_minus * self.mu
            model_weight = cur_client.beforeTrainModel
            for p_m, p_i in zip(self.mean_grad.parameters(), model_weight.parameters()):
                p_m.data += p_i.data.clone() * w

        # 设置全局模型
        self.convex_comb_grad = copy.deepcopy(client_list[0].beforeTrainModel)
        for cur_client in client_list:
            self.loss_minuses[cur_client.idx] = cur_client.Strategy.loss_minus * self.mu
            cur_client.model.load_state_dict(w_global)
            cur_client.Strategy.set_prev_mean_grad(self.mean_grad)

            # mu_a_i = self.mu * (1 / len(client_list)) # 加权权重
            mu_a_i = cur_client.Strategy.a_i * self.mu
            # grads, weights = [], []
            # for clt_idx, grad in self.uploaded_grads.items():
            #     weights.append(mu_a_i[clt_idx])
            #     grads.append(grad)
        
            for p_m in self.convex_comb_grad.parameters():
                p_m.data.zero_()
            for temp_client in client_list:
                model_weight = temp_client.beforeTrainModel
                for p_m, p_i in zip(self.convex_comb_grad.parameters(), model_weight.parameters()):
                    p_m.data += p_i.data.clone() * mu_a_i[0][cur_client.idx]
            cur_client.Strategy.set_prev_convex_comb_grad(self.convex_comb_grad, momentum=self.momentum)
            cur_client.Strategy.prev_loss_minuses = copy.deepcopy(self.loss_minuses)
        return None

    def TurboSVM(self, w_client, client_list, iter):
        
        # 首先使用FedAvg聚合
        w_global = self.Avg(w_client)
        self.server_model.load_state_dict(w_global)
        client_sample = [c.num_sample for c in client_list]
        self.Strategy.SVM_fit(client_list, client_sample, iter)
        
        return self.server_model.state_dict()

    def FedAu(self, w_client, client_list):
        w_accumulate = 0
        accumulated = 0
        step_size_global = 1.0
        for cur_client in client_list:
            w_accumulate += cur_client.Strategy.temp_clientweight
            accumulated += cur_client.Strategy.participate_count
        
        w_global = cur_client.Strategy.get_weight(self.server_model)
        w_tmp_a = torch.div(w_accumulate, torch.tensor(accumulated).to(self.device)).view(-1)
        w_global += torch.tensor(step_size_global).to(self.device) * w_tmp_a
        w_global = cur_client.Strategy.assign_flattened_weight(w_global)
        return w_global
    
    def PraVFed(self, w_te, client_list):
        for it in range(client_list[0].local_ep):
            act_dataloader = iter(client_list[0].train_loader)
            train_acc = []
            train_loss = []
            for d_i in range(len(client_list)):
                train_bar = tqdm(client_list[d_i].train_loader,
                                 desc=prGreen(f"train_local_ep {it + 1}, "
                                              f"client {d_i + 1}"), colour='cyan')
                for images, labels in train_bar:
                    try:
                        images_act, labels_act = next(act_dataloader)
                    except StopIteration:
                        # 当dataloader迭代完时，重新创建iterator
                        act_dataloader = iter(client_list[0].train_loader)
                        images_act, labels_act = next(act_dataloader)

                    local_embedding = []
                    local_pre = []
                    min_batch_size = min(images.size(0), labels_act.size(0))
                    images, labels = (images[:min_batch_size].to(self.device),
                                      labels[:min_batch_size].to(self.device))
                    images_act, labels_act = (images_act[:min_batch_size].cuda(self.device),
                                              labels_act[:min_batch_size].cuda(self.device))


                    clients = tqdm(client_list[1:],
                                   desc=prGreen(f"client {d_i + 1}"), colour='cyan')
                    for client in clients:
                        client.model.eval()
                        with torch.no_grad():
                            x1 = client.model(images)
                            local_embedding.append(x1)
                            pre = client.model.forward2(x1)

                            _, predicted = torch.max(pre.data, 1)
                            local_pre.append(predicted)

                    client_list[0].model.train()
                    client_list[0].optimizer.zero_grad()

                    # img, labels = next(act_dataloader)
                    # img, labels = images.cuda(self.device), labels.cuda(self.device)
                    x1_a = client_list[0].model(images_act)
                    weight_a = []
                    for iii in local_pre:
                        # _, iii = torch.max(iii.data, 1)
                        # weight_a.append(100 * (iii == labels).sum().item() / labels.size(0))
                        weight_a.append(100 * (iii == labels_act).sum().item() / labels_act.size(0))
                    global_embedding = client_list[0].Strategy.weight_aggregation(weight_a, local_embedding)
                    global_embedding = global_embedding.cuda(self.device)

                    all_x = global_embedding + x1_a
                    out_a = client_list[0].model.forward2(all_x, 'True')

                    loss_a = client_list[0].criterion(out_a, labels_act)
                    loss_a.backward()
                    client_list[0].optimizer.step()

                    train_accs = calculate_accuracy(out_a, labels)
                    train_acc.append(train_accs)
                    train_loss.append(loss_a)
                    train_bar.set_postfix({'train_Acc': (sum(train_acc) / len(train_acc)).item()})

        train_acc_all = (sum(train_acc) * 1.0 / len(train_acc)).item()
        train_loss_all = (sum(train_loss) * 1.0 / len(train_loss)).item()

        return train_acc_all, train_loss_all
    # def FedGPT(self, w_client, client_list, round):
    #      # 对conv1与mlp进行average, 对prompt进行低秩张量处理
    #     model_prompt_num_tokens = 6
    #     first_round = 40
    #     global_para = {}
    #     prompt_list = []
    #     # client_weight_list = []
    #     for i_client in client_list:
    #         # client_weight = len(eachClient_data_index[i_client])/sample_sum
    #         # client_weight_list.append(client_weight)
    #         if len(global_para) == 0:
    #             for k in i_client.model.state_dict().keys():
    #                 if 'prompt_layers' in k or 'head' in k:
    #                     global_para[k] = i_client.model.state_dict()[k]
    #                 if 'prompt_embeddings' in k:
    #                     for i_prompt in range(model_prompt_num_tokens):
    #                         prompt_list.append(i_client.model.state_dict()[k][:,i_prompt,:,:])
                             
    #         else:
    #             for k in i_client.model.state_dict().keys():
    #                 if 'prompt_layers' in k or 'head' in k:
    #                     global_para[k] +=  i_client.model.state_dict()[k]
    #                 if 'prompt_embeddings' in k:
    #                     for i_prompt in range(model_prompt_num_tokens):
    #                         prompt_list[i_prompt] = torch.cat((prompt_list[i_prompt], \
    #                         i_client.model.state_dict()[k][:,i_prompt,:,:]), dim=0)
        
    #     # print("***************")
    #     # print(prompt_list[i_prompt].shape)
    #     # print("***************")        
    #     ## prompt低秩张量优化
    #     # global_prompt = torch.Tensor([1, args.model_prompt_num_tokens, args.data_cropsize, args.data_cropsize])
    #     global_prompt = None
    #     # 遍历prompt_list，长度为prompt的个数
    #     for i_prompt in range(model_prompt_num_tokens):
    #         i_prompt_new = None
    #         if i_prompt == 0:
    #             ## prompt_list[i_prompt]的shape为[10,224,224], 调整为[224,224,10]
    #             if (round+1)<=first_round:
    #                 prompt_tensor = self.Strategy.T_SVD(round+1, prompt_list[i_prompt].view(self.FedGPT_args.data_cropsize, self.FedGPT_args.data_cropsize, self.FedGPT_args.n_selected_clients), k=int(224*self.FedGPT_args.ratio))
    #                 prompt_tensor = prompt_tensor.view(self.FedGPT_args.n_selected_clients, self.FedGPT_args.data_cropsize, self.FedGPT_args.data_cropsize)
    #             else:
    #                 prompt_tensor = prompt_list[i_prompt]
    #             # prompt_tensor, _ = ADMM(logger, prompt_list[i_prompt].cpu().numpy()) 
    #             # 遍历prompt_list中每个张量中的每一层，张量维度为selected_clients*N*N
    #             for i_client in range(len(client_list)):
    #                 if i_client == 0:
    #                     i_prompt_new = prompt_tensor[i_client,:,:]
    #                 else:
    #                     i_prompt_new = i_prompt_new + prompt_tensor[i_client,:,:]
    #             # i_prompt_new /= len(selected_clients)
    #             global_prompt = i_prompt_new.unsqueeze(0) 
    #             # global_prompt = torch.from_numpy(i_prompt_new).unsqueeze(0) 
    #         else:
    #             if (round+1)<=first_round:
    #                 prompt_tensor = self.Strategy.T_SVD(round+1, prompt_list[i_prompt].view(self.FedGPT_args.data_cropsize, self.FedGPT_args.data_cropsize, self.FedGPT_args.n_selected_clients),k=int(224*self.FedGPT_args.ratio))
    #                 prompt_tensor = prompt_tensor.view(self.FedGPT_args.n_selected_clients, self.FedGPT_args.data_cropsize, self.FedGPT_args.data_cropsize)
    #             else:
    #                 prompt_tensor = prompt_list[i_prompt]
    #             # prompt_tensor, _ = ADMM(logger, prompt_list[i_prompt].cpu().numpy())  
    #             # 遍历prompt_list中每个张量中的每一层，张量维度为selected_clients*N*N
    #             for i_client in range(len(client_list)):
    #                 if i_client == 0:
    #                     i_prompt_new =  prompt_tensor[i_client,:,:]
    #                 else:
    #                     i_prompt_new = i_prompt_new +  prompt_tensor[i_client,:,:]
    #             # i_prompt_new /= len(selected_clients)
    #             global_prompt = torch.cat((global_prompt, i_prompt_new.unsqueeze(0)), dim=0)
    #             # global_prompt = torch.cat((global_prompt, torch.from_numpy(i_prompt_new).unsqueeze(0)),dim=0)

    #     global_prompt = global_prompt.unsqueeze(dim=0)


    #     # global model加载参数
    #     for k in global_para.keys():
    #         self.server_model.state_dict()[k].data.copy_(global_para[k]) 
    #     self.server_model.state_dict()['prompt_embeddings'].data.copy_(global_prompt)    
        
    #     return self.server_model.state_dict()
    
    # 使用ACC进行早停
    # def EarlyStoping(self, current_acc):
    #     # pass
    #     if current_acc <= self.best_acc:
    #         self.counter += 1
    #         if self.counter >= self.MaxEpoch:
    #             self.stop = True
    #     else:
    #         self.best_acc = current_acc
    #         self.counter = 0
    #     return self.stop

    # 使用Loss进行早停
    def EarlyStoping(self, current_loss):
        # pass
        if current_loss >= self.best_loss:
            self.counter += 1
            if self.counter >= self.MaxEpoch:
                self.stop = True
        else:
            self.best_loss = current_loss
            self.counter = 0
        return self.stop