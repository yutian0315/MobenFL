import copy
from random import random
from torch.utils.data import DataLoader, SubsetRandomSampler
import torch
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm
########################### FedNP ################################

def calc_template(a, b, c, d):
    return (((a + b) * c) - (b * d))
def calc_statistics(x, y, a, b, EPS = 1e-5):
    ksei_square = math.pi / 8
    nu = a * (x + b)
    de = torch.sqrt(torch.relu(1 + ksei_square * a * a * y))
    return torch.sigmoid(nu / (de + EPS))

def get_ep_prior(theta_m, theta_s, fx, EPS = 1e-5, SQRT2 = math.sqrt(2), POW2_3O2 = math.pow(2, 1.5)):
    fx = fx.mean().squeeze()
    fxsq = fx * fx
    cm, cs = fx * theta_m, fxsq * theta_s

    e_1 = calc_statistics(cm, cs, 1, 0)
    e_2 = calc_statistics(cm, cs, 4 - 2 * SQRT2, math.log(SQRT2 + 1))
    e_3 = calc_statistics(cm, cs, 6 * (1 - 1 / POW2_3O2), math.log(POW2_3O2 - 1))

    _p_1 = calc_template(cm, cs, e_1, e_2)
    _p_2 = calc_template(cm, 2 * cs, e_2, e_3) ###
    s_0 = e_1
    s_1 = _p_1 / (s_0 * fx + EPS)
    s_2 = (cs * e_1 + calc_template(cm, cs, _p_1, _p_2)) / (s_0 * fxsq + EPS)

    theta_m, theta_s = s_1, torch.relu(s_2 - s_1 * s_1) + EPS
    theta_m = torch.clamp(theta_m, EPS, 5)
    theta_s = torch.clamp(theta_s, EPS, 5)
    del cm, cs, e_1, e_2, e_3, s_0, s_1, s_2
    return theta_m, theta_s


def merge_ep_prior_and_get_cavity(client_m, client_s, EPS = 1e-5):
    lmd = [(1 / (s + EPS)) for s in client_s]
    theta_s = 1 / (sum(lmd) + EPS)
    theta_m = theta_s * sum([m * l for m, l in zip(client_m, lmd)])
    theta_m = torch.clamp(theta_m, EPS, 5)
    theta_s = torch.clamp(theta_s, EPS, 5)
    cavities = []
    for i in range(len(client_m)):
        rest_lmd = lmd[:i] + lmd[i + 1:]
        rest_m = client_m[:i] + client_m[i + 1:]
        c_s = (1 / (sum(rest_lmd) + EPS))
        c_m = (c_s * sum([m * l for m, l in zip(rest_m, rest_lmd)]))
        cavities.append((c_m, c_s))

    return theta_m, theta_s, cavities


def remove_cavity(tm, ts, cm, cs, EPS = 1e-5):
    tb = tm / (ts + EPS)
    td = -0.5 / (ts + EPS)
    cb = cm / (cs + EPS)
    cd = -0.5 / (cs + EPS)
    qb = tb - cb
    qd = torch.relu(td - cd) + EPS
    qs = - 2 / (qd + EPS)
    qm = qb * qs
    qm = torch.clamp(qm, EPS, 5)
    qs = torch.clamp(qs, EPS, 5)
    return qm, qs



########################### RFLM ################################


class RFLM_Strategy:
    """
    https://github.com/baofengguat/RFLM-project/tree/master
    """
    def __init__(self, arg):
        self.arg = arg
        self.device = arg.device

    def sd_matrixing(self, state_dic):
        """
        Turn state dic into a vector
        :param state_dic:
        :return:
        """
        keys = []
        param_vector = None
        for key, param in state_dic.items():
            keys.append(key)
            if param_vector is None:
                param_vector = param.clone().detach().flatten().cpu()
            else:
                if len(list(param.size())) == 0:
                    param_vector = torch.cat((param_vector, param.clone().detach().view(1).cpu().type(torch.float32)), 0)
                else:
                    param_vector = torch.cat((param_vector, param.clone().detach().flatten().cpu()), 0)
        return param_vector

    def generate_adj(self, param_metrix, subgraph_size, device):
        from scipy import stats
        # dist_metrix = torch.zeros((len(param_metrix), len(param_metrix)))

        Node_relationship_metrix = torch.zeros((len(param_metrix), len(param_metrix)))
        for i in range(len(param_metrix)):
            for j in range(len(param_metrix)):
                # if args.Node_relationship == "MI":
                #     Node_relationship_metrix[i][j] = mutual_info_score(param_metrix[i], param_metrix[j])
                # if args.Node_relationship == "cos":
                #     Node_relationship_metrix[i][j] = 1 - spatial.distance.cosine(param_metrix[i].view(1, -1), param_metrix[j].view(1, -1))
                # if args.Node_relationship == "pairwise_distance":
                #     Node_relationship_metrix[i][j] = torch.nn.functional.pairwise_distance(
                #     param_metrix[i].view(1, -1), param_metrix[j].view(1, -1), p=2).clone().detach()
                # if args.Node_relationship == "wasserstein_distance":
                Node_relationship_metrix[i][j] = stats.wasserstein_distance(param_metrix[i], param_metrix[j])

        Node_relationship_metrix = torch.nn.functional.normalize(Node_relationship_metrix).to(device)

        gc = GraphConstructor(Node_relationship_metrix.shape[0], subgraph_size, 40,
                              device, 3).to(device)
        idx = torch.arange(Node_relationship_metrix.shape[0]).to(device)
        optimizer = torch.optim.Adam(gc.parameters(), lr=0.0001, weight_decay=1e-5)

        for e in range(5):
            optimizer.zero_grad()
            adj = gc(idx)
            adj = torch.nn.functional.normalize(adj)
            # loss = torch.nn.functional.mse_loss(adj, dist_metrix)
            loss = torch.nn.functional.mse_loss(adj, Node_relationship_metrix)
            loss.backward()
            optimizer.step()

        adj = gc.eval(idx).to("cpu")
        return adj

    def normalize_adj(self, mx):
        import scipy.sparse as sp
        """Row-normalize sparse matrix"""
        rowsum = np.array(mx.sum(1))
        r_inv = np.power(rowsum, -1).flatten()
        r_inv[np.isinf(r_inv)] = 0.
        r_mat_inv = sp.diags(r_inv)
        mx = r_mat_inv.dot(mx)
        return mx

    def average_dic(self, model_dic, dp=0.):
        import copy
        w_avg = copy.deepcopy(model_dic[0])
        for k in w_avg.keys():
            for i in range(1, len(model_dic)):
                w_avg[k] = w_avg[k].data.clone().detach() + model_dic[i][k].data.clone().detach()
            w_avg[k] = w_avg[k].data.clone().detach().div(len(model_dic)) + torch.mul(torch.randn(w_avg[k].shape), dp)
        return w_avg
    def client_value(self, model, dataloader):
        value_id = []
        for batch_idx, (images, labels) in enumerate(dataloader):
            images, labels = images.to(self.device), labels.to(self.device)
            output = model(images)
            preds, pred = output.data.cpu().topk(1, dim=1)
            value_id.append(preds.cpu().squeeze().detach().numpy())
        return value_id

    def information_merge(self, sum_value):
        s = []
        for list in sum_value:
            k = [j for i in list for j in i]
            s.append(torch.tensor(k))
        value_metrix = torch.stack(s, 0)
        return value_metrix

    def graph_common(self, w_client, pre_A, value_metrix):
        keys = []
        key_shapes = []
        param_metrix = []
        for model in w_client:
            param_metrix.append(self.sd_matrixing(model).clone().detach())
        param_metrix = torch.stack(param_metrix)
        vector_common = value_metrix
        for key, param in w_client[0].items():
            keys.append(key)
            key_shapes.append(list(param.data.shape))
        # constract adj
        subgraph_size = min(30, vector_common.shape[0])
        A = self.generate_adj(vector_common, subgraph_size, self.device).cpu().detach().numpy()
        # A = self.normalize_adj(A)
        A = torch.tensor(A)
        A = (1 - 0.05) * pre_A + 0.05 * A

        # Aggregating
        aggregated_param = torch.mm(A, param_metrix)
        for i in range(3 - 1):
            aggregated_param = torch.mm(A, aggregated_param)
        new_param_matrix = (1 * aggregated_param) + ((1 - 0.3) * param_metrix)

        # reconstract parameter
        for i in range(len(w_client)):
            pointer = 0
            for k in range(len(keys)):
                num_p = 1
                for n in key_shapes[k]:
                    num_p *= n
                w_client[i][keys[k]] = new_param_matrix[i][pointer:pointer + num_p].reshape(key_shapes[k])
                pointer += num_p

        return w_client

    def read_out(self, personalized_models):
        # average pooling as read out function
        global_model = self.average_dic(personalized_models)
        # return [global_model] * len(personalized_models)
        return global_model
class GraphConstructor(nn.Module):
    def __init__(self, nnodes, k, dim, device, alpha=3, static_feat=None):
        super(GraphConstructor, self).__init__()
        self.nnodes = nnodes
        if static_feat is not None:
            xd = static_feat.shape[1]
            self.lin1 = nn.Linear(xd, dim)
            self.lin2 = nn.Linear(xd, dim)
        else:
            self.emb1 = nn.Embedding(nnodes, dim)
            self.emb2 = nn.Embedding(nnodes, dim)
            self.lin1 = nn.Linear(dim, dim)
            self.lin2 = nn.Linear(dim, dim)

        self.device = device
        self.k = k
        self.dim = dim
        self.alpha = alpha
        self.static_feat = static_feat

    def forward(self, idx):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha*self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha*self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0)) - torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha*a))

        return adj

    def eval(self, idx, full=False):
        if self.static_feat is None:
            nodevec1 = self.emb1(idx)
            nodevec2 = self.emb2(idx)
        else:
            nodevec1 = self.static_feat[idx, :]
            nodevec2 = nodevec1

        nodevec1 = torch.tanh(self.alpha*self.lin1(nodevec1))
        nodevec2 = torch.tanh(self.alpha*self.lin2(nodevec2))

        a = torch.mm(nodevec1, nodevec2.transpose(1, 0))-torch.mm(nodevec2, nodevec1.transpose(1, 0))
        adj = F.relu(torch.tanh(self.alpha*a))

        if not full:
            mask = torch.zeros(idx.size(0), idx.size(0)).to(self.device)
            mask.fill_(float('0'))
            s1, t1 = adj.topk(self.k, 1)
            mask.scatter_(1, t1, s1.fill_(1))
            adj = adj*mask

        return adj

########################### HarmoFL ################################
    """
    https://github.com/med-air/HarmoFL
    """
# 没有实现Amp_Norm
# class WPOptim(torch.optim.Optimizer):
#     def __init__(self, params, base_optimizer, alpha=0.05, **kwargs):
#         defaults = dict(alpha=alpha, **kwargs)
#         super(WPOptim, self).__init__(params, defaults)
#         self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
#         self.param_groups = self.base_optimizer.param_groups
#
#     @torch.no_grad()
#     def generate_delta(self, zero_grad=False):
#         device = self.param_groups[0]["params"][0].device
#         grad_norm = torch.norm(
#             torch.stack([
#                 (1.0 * p.grad).norm(p=2).to(device)
#                 for group in self.param_groups for p in group["params"]
#                 if p.grad is not None]),p=2
#         )
#         for group in self.param_groups:
#             scale = group["alpha"] / (grad_norm + 1e-12)
#             for p in group["params"]:
#                 if p.grad is None: continue
#                 delta = 1.0 * p.grad * scale.to(p)
#                 p.add_(delta)
#                 self.state[p]["delta"] = delta
#
#         if zero_grad: self.zero_grad()
#
#     @torch.no_grad()
#     def step(self, zero_grad=False):
#         for group in self.param_groups:
#             for p in group["params"]:
#                 if p.grad is None: continue
#                 p.sub_(self.state[p]["delta"])
#         self.base_optimizer.step()
#         if zero_grad: self.zero_grad()
# from models.method import ResNet18
# class HarmoFL_Strategy:
#     """
#     https://github.com/med-air/HarmoFL
#     """
#     def __init__(self, arg):
#         self.arg = arg
#         self.device = arg.device
#         self.loss = nn.CrossEntropyLoss()
#         self.alpha = 0.05
#         # self.model = ResNet18(self.arg.num_class).to(self.device)
#     def WPOptim(self, model, inputs, labels):
#         model_state_dict = model.state_dict()
#         temp_model = copy.deepcopy(model)
#         # 提取梯度
#         group_param = []
#         group_name = []
#         for name, param in model.named_parameters():
#             group_param.append(param)
#             group_name.append(name)

#         # 梯度缩放
#         stacked_gradients = torch.stack(
#             [(1.0 * p.grad).norm(p=2).to(self.device) for p in group_param if p.grad is not None])
#         total_gradient_norm = torch.norm(stacked_gradients, p=2)
#         scale = self.alpha / (total_gradient_norm + 1e-12)

#         # 使用克隆模型
#         for name, p in zip(group_name, group_param):
#             param = model_state_dict[name]
#             if p.grad is None: continue
#             delta = 1.0 * p.grad * scale.to(p)
#             param.add(delta)
#         # 计算新loss
#         temp_model.load_state_dict(model_state_dict)

#         result = temp_model(inputs)
#         l = self.loss(result, labels)

#         return l

class WPOptim(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, alpha=0.05, **kwargs):
        defaults = dict(alpha=alpha, **kwargs)
        super(WPOptim, self).__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups

    @torch.no_grad()
    def generate_delta(self, zero_grad=False):
        device = self.param_groups[0]["params"][0].device
        grad_norm = torch.norm(
            torch.stack([
                (1.0 * p.grad).norm(p=2).to(device)
                for group in self.param_groups for p in group["params"]
                if p.grad is not None]), p=2
        )
        for group in self.param_groups:
            scale = group["alpha"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None: continue
                delta = 1.0 * p.grad * scale.to(p)
                p.add_(delta)
                self.state[p]["delta"] = delta

        if zero_grad: self.zero_grad()

    @torch.no_grad()
    def step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None: continue
                p.sub_(self.state[p]["delta"])
        self.base_optimizer.step()
        if zero_grad: self.zero_grad()

########################### FedALA ################################

    """
    https://github.com/TsingZ0/FedALA
    """
class FedALA_Strategy:

    def __init__(self, arg, DataLoader, idx):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.rand_percent = 0.8
        self.layer_idx = 10
        self.eta = 1
        self.start_phase = True

        self.DataLoader = DataLoader
        self.num_data = (len(self.DataLoader)-1) * self.arg.batch_size # 计算多少数据
        self.weights = None
        self.num_pre_loss = 5
        self.threshold = 0.1
        self.cid = idx
    def adaptive_local_aggregation(self, local_model, global_model):
        """
        Args:
            global_model: The received global/aggregated model.
            local_model: The trained local model.
        """


        num_samples = int(self.num_data * self.rand_percent)
        sampler = SubsetRandomSampler(torch.randperm(self.num_data)[:num_samples])
        # rand_num = int(self.rand_percent * len(self.DataLoader))
        # rand_idx = random.randint(0, len(self.DataLoader) - rand_num)
        rand_loader = DataLoader(self.DataLoader.dataset, batch_size=self.arg.batch_size, num_workers=self.arg.num_workers, pin_memory=True, sampler=sampler)

        # rand_loader = DataLoader(self.train_data[rand_idx:rand_idx + rand_num], self.batch_size, drop_last=False)

        # obtain the references of the parameters
        params_g = list(global_model.parameters())
        params = list(local_model.parameters())

        # deactivate ALA at the 1st communication iteration
        # if torch.sum(params_g[0] - params[0]) == 0:
        #     return

        # preserve all the updates in the lower layers
        for param, param_g in zip(params[:-self.layer_idx], params_g[:-self.layer_idx]):
            param.data = param_g.data.clone()

        # temp local model only for weight learning
        model_t = copy.deepcopy(local_model)
        params_t = list(model_t.parameters())

        # only consider higher layers
        params_p = params[-self.layer_idx:]
        params_gp = params_g[-self.layer_idx:]
        params_tp = params_t[-self.layer_idx:]

        # frozen the lower layers to reduce computational cost in Pytorch
        for param in params_t[:-self.layer_idx]:
            param.requires_grad = False

        # used to obtain the gradient of higher layers
        # no need to use optimizer.step(), so lr=0
        optimizer = torch.optim.SGD(params_tp, lr=0)

        # initialize the weight to all ones in the beginning
        if self.weights == None:
            self.weights = [torch.ones_like(param.data).to(self.device) for param in params_p]

        # initialize the higher layers in the temp local model
        for param_t, param, param_g, weight in zip(params_tp, params_p, params_gp,
                                                   self.weights):
            param_t.data = param + (param_g - param) * weight

        # weight learning
        losses = []  # record losses
        cnt = 0  # weight training iteration counter
        while True:
            for x, y in rand_loader:
                # if type(x) == type([]):
                #     x[0] = x[0].to(self.device)
                # else:
                x = x.to(self.device)
                y = y.to(self.device)
                optimizer.zero_grad()
                output = model_t(x)
                loss_value = self.loss(output, y)  # modify according to the local objective
                loss_value.backward()

                # update weight in this batch
                for param_t, param, param_g, weight in zip(params_tp, params_p,
                                                           params_gp, self.weights):
                    weight.data = torch.clamp(
                        weight - self.eta * (param_t.grad * (param_g - param)), 0, 1)

                # update temp local model in this batch
                for param_t, param, param_g, weight in zip(params_tp, params_p,
                                                           params_gp, self.weights):
                    param_t.data = param + (param_g - param) * weight

            losses.append(loss_value.item())
            cnt += 1

            # only train one epoch in the subsequent iterations
            if not self.start_phase:
                break

            # train the weight until convergence
            if len(losses) > self.num_pre_loss and np.std(losses[-self.num_pre_loss:]) < self.threshold:
                print('Client:', self.cid, '\tStd:', np.std(losses[-self.num_pre_loss:]),
                      '\tALA epochs:', cnt)
                break

        self.start_phase = False

        # obtain initialized local model
        for param, param_t in zip(params_p, params_tp):
            param.data = param_t.data.clone()

        return local_model.state_dict()

########################### ProxyFL ################################
    """
    https://github.com/layer6ai-labs/ProxyFL
    """

class ProxyFL_Strategy:

    def __init__(self, arg, DataLoader, model, is_DP=False):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.proxy_model = copy.deepcopy(model)
        self.DataLoader = DataLoader


        self.num_data = len(self.DataLoader.dataset)
        self.KL_Loss = nn.KLDivLoss(reduction='batchmean')
        self.Softmax = nn.Softmax(dim=-1)
        self.LogSoftmax = nn.LogSoftmax(dim=-1)
        self.dml_weight = 0.5

        if is_DP:
            self.proxy_optimizer = self.init_dp_optimizer(self.proxy_model)
        else:
            self.proxy_optimizer = torch.optim.Adam(self.proxy_model.parameters(),lr=self.arg.client_lr,weight_decay=self.arg.client_wd)

    def init_dp_optimizer(self, proxy_model):
        from opacus import PrivacyEngine
        optimizer = torch.optim.Adam(proxy_model.parameters(),lr=self.arg.client_lr,weight_decay=self.arg.client_wd)
        orders = [1 + x / 10. for x in range(1, 100)] + list(range(12, 64))
        privacy_engine = PrivacyEngine(
            proxy_model,
            sample_rate=self.arg.batch_size / self.num_data,
            alphas=orders,
            noise_multiplier=1.0,
            max_grad_norm=1.0,
        )
        privacy_engine.attach(optimizer)
        return optimizer

########################### FedGH ################################
    """
    https://github.com/LipingYi/FedGH
    """
from tqdm import tqdm
class FC(nn.Module):
    def __init__(self, in_dim=512, out_dim=10):
        super(FC, self).__init__()
        self.fc = nn.Linear(in_dim, out_dim)
    def forward(self, x):
        out = self.fc(x)
        return out
class FedGH_Strategy:

    def __init__(self, arg, hidden_dim):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.head_cls = FC(hidden_dim, self.arg.num_class)
        self.head_cls.to(self.device)
        self.optimizer = torch.optim.Adam(self.head_cls.parameters(), lr=0.01)

    def train_head_cls(self, train_data):

        for data_label in tqdm(train_data):
            self.optimizer.zero_grad()
            data, label = data_label
            data = data.to(self.device)
            label = label.to(self.device)
            pred = self.head_cls(data)
            loss = self.loss(pred, label)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.head_cls.parameters(), 50)
            self.optimizer.step()
        return self.head_cls.state_dict()


########################### FCCL ################################
    """
    https://github.com/WenkeHuang/FCCL
    """
import torchvision
class FCCL_Strategy:

    def __init__(self, arg):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.publoader = self.Publoader(self.arg.num_class)
        self.arg.temp = 0.02
        self.arg.dis_power = 3

    def Publoader(self, num_class):
        transform = torchvision.transforms.Compose([
            torchvision.transforms.Resize([224, 224]),
            torchvision.transforms.ToTensor(),
            torchvision.transforms.Normalize((0.4802, 0.4480, 0.3975), (0.2770, 0.2691, 0.2821))
        ])

        train_dataset = torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=transform)
        # test_dataset = torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=transform)
        classes_to_drop = np.random.choice(range(10), num_class, replace=True)

        # 删除选定类别的数据
        train_indices = [i for i, (_, label) in enumerate(train_dataset) if label not in classes_to_drop]
        train_dataset = torch.utils.data.Subset(train_dataset, train_indices)

        # test_indices = [i for i, (_, label) in enumerate(test_dataset) if label not in classes_to_drop]
        # test_dataset = torch.utils.data.Subset(test_dataset, test_indices)

        # 数据加载器
        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True, num_workers=8, persistent_workers=True)
        # test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=128, shuffle=False)

        # # 检查数据集大小
        # print("训练集大小:", len(train_dataset))
        # print("测试集大小:", len(test_dataset))
        return train_loader

    def col_update(self, client_list):
        # epoch_loss_dict = {}
        for pub_epoch_idx in range(1):
            for images, _ in tqdm(self.publoader):
                # batch_loss_dict = {}
                linear_output_list = []
                linear_output_target_list = []
                logitis_sim_list = []
                logits_sim_target_list = []
                images = images.to(self.device)

                for _, client in enumerate(client_list):
                    # net = net.to(self.device)
                    client.model.train()
                    linear_output = client.model(images)
                    linear_output_target_list.append(linear_output.clone().detach().cpu())
                    linear_output_list.append(linear_output)
                    features = client.model.features(images)
                    features = F.normalize(features, dim=1)
                    logits_sim = self._calculate_isd_sim(features)
                    logits_sim_target_list.append(logits_sim.clone().detach().cpu())
                    logitis_sim_list.append(logits_sim)

                for net_idx, client in enumerate(client_list):
                    '''
                    FCCL Loss for overall Network
                    '''
                    # optimizer = optim.Adam(net.parameters(), lr=self.public_lr)

                    linear_output = linear_output_list[net_idx]
                    linear_output_target_avg_list = []
                    for k in range(self.arg.num_client):
                        linear_output_target_avg_list.append(linear_output_target_list[k])
                    linear_output_target_avg = torch.mean(torch.stack(linear_output_target_avg_list), 0)

                    z_1_bn = (linear_output - linear_output.mean(0)) / linear_output.std(0)
                    z_2_bn = (linear_output_target_avg - linear_output_target_avg.mean(0)) / linear_output_target_avg.std(0)
                    c = z_1_bn.T @ z_2_bn.to(self.device)
                    c.div_(len(images))

                    on_diag = torch.diagonal(c).add_(-1).pow_(2).sum()
                    off_diag = self._off_diagonal(c).add_(1).pow_(2).sum()
                    fccl_loss = on_diag + 0.0051 * off_diag

                    logits_sim = logitis_sim_list[net_idx]
                    logits_sim_target_avg_list = []
                    for k in range(self.arg.num_client):
                        logits_sim_target_avg_list.append(logits_sim_target_list[k])
                    logits_sim_target_avg = torch.mean(torch.stack(logits_sim_target_avg_list), 0)

                    inputs = F.log_softmax(logits_sim, dim=1).cpu()
                    targets = F.softmax(logits_sim_target_avg, dim=1)
                    loss_distill = F.kl_div(inputs, targets, reduction='batchmean')
                    loss_distill = self.arg.dis_power * loss_distill

                    client_list[net_idx].optimizer.zero_grad()
                    col_loss = fccl_loss + loss_distill
                    # batch_loss_dict[net_idx] = {'fccl': round(fccl_loss.item(), 3), 'distill': round(loss_distill.item(), 3)}
                    #
                    # if batch_idx == len(publoader) - 2:
                    #     print('Communcation: ' + str(communication_idx) + 'Net: ' + str(net_idx) + 'FCCL: ' + str(round(fccl_loss.item(), 3)) + 'Disti: ' + str(
                    #         round(loss_distill.item(), 3)))
                    col_loss.backward()
                    client_list[net_idx].optimizer.step()
                # epoch_loss_dict[batch_idx] = batch_loss_dict
        return None
    def _calculate_isd_sim(self, features):
        sim_q = torch.mm(features, features.T)
        logits_mask = torch.scatter(
            torch.ones_like(sim_q),
            1,
            torch.arange(sim_q.size(0)).view(-1, 1).to(self.device),
            0
        )
        row_size = sim_q.size(0)
        sim_q = sim_q[logits_mask.bool()].view(row_size, -1)
        return sim_q / self.arg.temp
    def _off_diagonal(self, x):
        n, m = x.shape
        assert n == m
        return x.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()


########################### GPFL ################################
    """
   https://github.com/TsingZ0/GPFL
    """
class GCE(nn.Module):
    def __init__(self, in_features, num_classes, dev='cpu'):
        super(GCE, self).__init__()
        self.in_features = in_features
        self.num_classes = num_classes
        self.embedding = nn.Embedding(num_classes, in_features)
        self.dev = dev

    def forward(self, x, label):
        embeddings = self.embedding(torch.tensor(range(self.num_classes), device=self.dev))
        cosine = F.linear(F.normalize(x), F.normalize(embeddings))
        one_hot = torch.zeros(cosine.size(), device=self.dev)
        one_hot.scatter_(1, label.view(-1, 1).long(), 1)

        softmax_value = F.log_softmax(cosine, dim=1)
        softmax_loss = one_hot * softmax_value
        softmax_loss = - torch.mean(torch.sum(softmax_loss, dim=1))

        return softmax_loss


class CoV(nn.Module):
    def __init__(self, in_dim):
        super(CoV, self).__init__()

        self.Conditional_gamma = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.LayerNorm([in_dim]),
        )
        self.Conditional_beta = nn.Sequential(
            nn.Linear(in_dim, in_dim),
            nn.ReLU(),
            nn.LayerNorm([in_dim]),
        )
        self.act = nn.ReLU()

    def forward(self, x, context):
        gamma = self.Conditional_gamma(context)
        beta = self.Conditional_beta(context)

        out = torch.multiply(x, gamma + 1)
        out = torch.add(out, beta)
        out = self.act(out)
        return out
import torchvision
class GPFL_Strategy:

    def __init__(self, arg, trainloader, model):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.feature_dim = list(model.fc.parameters())[0].shape[1]
        self.lamda = 0.0001
        self.GCE = GCE(in_features=self.feature_dim,
                            num_classes=self.arg.num_class,
                            dev=self.device).to(self.device)

        self.GCE_frozen = copy.deepcopy(self.GCE)

        self.CoV = CoV(self.feature_dim).to(self.device)
        self.GCE_opt = torch.optim.Adam(self.GCE.parameters(),lr=0.0001)
        self.CoV_opt = torch.optim.Adam(self.CoV.parameters(),lr=0.0001)
        self.personalized_conditional_input = torch.zeros(self.feature_dim).to(self.device)
        self.generic_conditional_input = torch.zeros(self.feature_dim).to(self.device)

        self.sample_per_class = torch.zeros(self.arg.num_class).to(self.device)
        for x, y in tqdm(trainloader):
            for yy in y:
                self.sample_per_class[yy.item()] += 1
        self.sample_per_class = self.sample_per_class / torch.sum(self.sample_per_class)

    def set_GCE(self, GCE):
        self.generic_conditional_input = torch.zeros(self.feature_dim).to(self.device)
        self.personalized_conditional_input = torch.zeros(self.feature_dim).to(self.device)

        embeddings = self.GCE.embedding(torch.tensor(range(self.arg.num_class), device=self.device))
        for l, emb in enumerate(embeddings):
            self.generic_conditional_input.data += emb / self.arg.num_class
            self.personalized_conditional_input.data += emb * self.sample_per_class[l]

        for new_param, old_param in zip(GCE.parameters(), self.GCE.parameters()):
            old_param.data = new_param.data.clone()

        self.GCE_frozen = copy.deepcopy(self.GCE)

    def set_CoV(self, CoV):
        for new_param, old_param in zip(CoV.parameters(), self.CoV.parameters()):
            old_param.data = new_param.data.clone()

########################### PGFed ################################
    """
   https://github.com/ljaiverson/pgfed
    """

class PGFed_Strategy_Server:
    def __init__(self,):
        pass
    def model_weighted_sum(self, model, models, weights):
        for p_m in model.parameters():
            p_m.data.zero_()
        for w, m_i in zip(weights, models):
            for p_m, p_i in zip(model.parameters(), m_i.parameters()):
                p_m.data += p_i.data.clone() * w

class PGFed_Strategy:

    def __init__(self, arg, trainloader, model):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.lambdaa = 0.01
        self.prev_loss_minuses = {}
        self.prev_mean_grad = None
        self.prev_convex_comb_grad = None
        self.a_i = self.alpha_mat = (torch.ones((1, self.arg.num_client)) / self.arg.num_client).to(self.device)
        self.loss_minus = 0
        self.prev_loss_minuses = {}


        # self.sample_per_class = torch.zeros(self.arg.num_class).to(self.device)
        # for x, y in tqdm(trainloader):
        #     for yy in y:
        #         self.sample_per_class[yy.item()] += 1
        # self.sample_per_class = self.sample_per_class / torch.sum(self.sample_per_class)

    def l2_squared_diff(self, w1, w2, requires_grad=True):
        """ Return the sum of squared difference between two models. """
        diff = 0.0
        for p1, p2 in zip(w1.parameters(), w2.parameters()):
            if requires_grad:
                diff += torch.sum(torch.pow(p1 - p2, 2))
            else:
                diff += torch.sum(torch.pow(p1.data - p2.data, 2))
        return diff

    def model_dot_product(self, w1, w2, requires_grad=True):
        """ Return the sum of squared difference between two models. """
        dot_product = 0.0
        for p1, p2 in zip(w1.parameters(), w2.parameters()):
            if requires_grad:
                dot_product += torch.sum(p1 * p2)
            else:
                dot_product += torch.sum(p1.data * p2.data)
        return dot_product
    
    def update_a_i(self, dot_prod):
        for clt_j, mu_loss_minus in self.prev_loss_minuses.items():
            self.a_i[0][clt_j] -= self.lambdaa * (mu_loss_minus + dot_prod)
            self.a_i[0][clt_j] = max(self.a_i[0][clt_j], 0.0)

    def set_model(self, old_m, new_m, momentum=0.0):
        for p_old, p_new in zip(old_m.parameters(), new_m.parameters()):
            p_old.data = (1 - momentum) * p_new.data.clone() + momentum * p_old.data.clone()

    def set_prev_mean_grad(self, mean_grad):
        if self.prev_mean_grad is None:
            self.prev_mean_grad = copy.deepcopy(mean_grad)
        else:
            self.set_model(self.prev_mean_grad, mean_grad)
        
    def set_prev_convex_comb_grad(self, convex_comb_grad, momentum=0.0):
        if self.prev_convex_comb_grad is None:
            self.prev_convex_comb_grad = copy.deepcopy(convex_comb_grad)
        else:
            self.set_model(self.prev_convex_comb_grad, convex_comb_grad, momentum=momentum)


# https://github.com/Kasneci-Lab/TurboSVM-FL
from sklearn import svm
class TurboSVM_Strategy:

    def __init__(self, arg, trainloader, model):
        self.arg = arg
        self.device = arg.device
        self.loss = nn.CrossEntropyLoss()
        self.model = model
        self.global_optim = torch.optim.Adam(self.model.parameters(), lr = self.arg.client_lr)
        self.logits_optim = torch.optim.Adam(self.model.fc.parameters(), lr = self.arg.client_lr, eps = 1e-5)
        self.class_C = self.model.fc.weight.shape[0]
        self.spreadout = True #whether to apply max-margin spread-out regularization or not.

    def SVM_fit(self, client_list, num_client_sample, current_global_epoch):
        num_class = self.model.fc.weight.shape[0]
        if self.class_C <= 1.0: # proportion
            num_update_class = min(max(math.floor(self.class_C * num_class), 2), num_class)
        else: # class_C itself is num_update_class
            num_update_class = min(self.class_C, num_class)
        classes = np.random.choice(num_class, num_update_class, replace = False).tolist()
        classes.sort() # must be sorted when more than 2 classes, as svm coefs are sorted based on class id

            # class embeddings, class labels, and client weights
        x, y, w = [], [], []
        for m, cw in zip(client_list, num_client_sample):
            wb = torch.cat((m.model.fc.weight[classes], m.model.fc.bias[classes].view(-1, 1)), axis = 1).detach()
            x.append(wb)
            y += classes
            w += [cw] * num_update_class
        x = torch.cat(x)
        
        assert(len(x) == len(y) == len(w)) # x, y, w should have same length
        # fit SVM
        C = (self.arg.epoch - current_global_epoch) / self.arg.epoch # decreasing C successively --> increasing number of support vectors successively
        clf = svm.SVC(kernel = 'linear', max_iter = 50, tol = 1e-3, C = C)
        clf.fit(x.cpu(), y)

        # collect support vectors and their weights
        SVCs = {class_id : [] for class_id in classes}
        ws   = {class_id : [] for class_id in classes}
        for svc_id in clf.support_:
            svc   = x[svc_id]
            svc_w = w[svc_id]
            class_id = y[svc_id]
            SVCs[class_id].append(svc)
            ws[class_id].append(svc_w)

        # apply spreadout regularization
        if self.spreadout:
            loss = 0
            h_id = 0 # id for hyperplane
            for class_a_idx in range(num_update_class):
                class_a = classes[class_a_idx]
                w_a = torch.cat([self.model.fc.weight[class_a], self.model.fc.bias[class_a].view(-1)])

                for class_b_idx in range(class_a_idx + 1, num_update_class):
                    class_b = classes[class_b_idx]
                    w_b = torch.cat([self.model.fc.weight[class_b], self.model.fc.bias[class_b].view(-1)])
                    hyperplane_ab = torch.tensor(clf.coef_[h_id]).float().to(self.device)
                    similarity = torch.exp(- ((torch.dot(w_a - w_b, hyperplane_ab) / hyperplane_ab.norm()) ** 2) / 2)
                    loss += similarity
                    h_id += 1
        loss.backward()
        self.logits_optim.step()
        self.logits_optim.zero_grad()


# https://github.com/bytedance/FedDecorr/tree/master

class FedDecorr_Strategy:

    def __init__(self, arg, trainloader, model):
        self.eps = 1e-8
        self.feddecorr_coef = 0.1
    def _off_diagonal(self, mat):
        # return a flattened view of the off-diagonal elements of a square matrix
        n, m = mat.shape
        assert n == m
        return mat.flatten()[:-1].view(n - 1, n + 1)[:, 1:].flatten()
    
    def FedDecorrLoss(self, x):
        N, C = x.shape
        if N == 1:
            return 0.0
        x = x - x.mean(dim=0, keepdim=True)
        x = x / torch.sqrt(self.eps + x.var(dim=0, keepdim=True))
        corr_mat = torch.matmul(x.t(), x)
        loss = (self._off_diagonal(corr_mat).pow(2)).mean()
        loss = loss / N
        return loss
    
# https://github.com/bytedance/FedDecorr/tree/master
class MOON_Strategy:
    def __init__(self, arg, trainloader, model):
        self.arg = arg
        self.model = model
        self.mu = 1.0
        self.proj_dim = 256
        self.temperature = 0.5
        self.use_proj_head = True
        self.cos_sim = torch.nn.CosineSimilarity(dim=-1)
    class ContrastiveModelWrapper(nn.Module):
        def __init__(self, base_model, use_proj_head, proj_dim):
            # super(ContrastiveModelWrapper, self).__init__()
            self.features = base_model
            self.repres_dim = base_model.classifier.in_features
            self.n_class = base_model.classifier.out_features
            self.use_proj_head = use_proj_head
            self.proj_dim = proj_dim
            if use_proj_head:
                self.l1 = nn.Linear(self.repres_dim, self.repres_dim // 2)
                self.l2 = nn.Linear(self.repres_dim // 2, self.proj_dim)
                self.classifier = nn.Linear(self.proj_dim, self.n_class)
            else:
                self.classifier = nn.Linear(self.repres_dim, self.n_class)
            # remove the classifier of the original model
            self.features.classifier = nn.Sequential()
        def forward(self, x, return_features=False):
            h = self.features(x)
            if self.use_proj_head:
                h = self.l1(h)
                h = F.relu(h)
                h = self.l2(h)
            out = self.classifier(h)
            if return_features:
                return out, h
            else:
                return out
            

# https://github.com/IBM/fedau
import collections
from functools import reduce
class FedAu_Strategy:
    def __init__(self, arg, trainloader, model):
        self.arg = arg
        self.model = model
        self.weights_key_list = None
        self.weights_size_list = None
        self.weights_num_list = None
        self.temp_clientweight = None

        self._get_weight_info()
        self.participate_count = 0
    def assign_flattened_weight(self, w):
        weight_dic = collections.OrderedDict()
        start_index = 0

        for i in range(len(self.weights_key_list)):
            sub_weight = w[start_index:start_index+self.weights_num_list[i]]
            if len(sub_weight) > 0:
                weight_dic[self.weights_key_list[i]] = sub_weight.view(self.weights_size_list[i])
            else:
                weight_dic[self.weights_key_list[i]] = torch.tensor(0)
            start_index += self.weights_num_list[i]
        # self.model.load_state_dict(weight_dic)
        return weight_dic

    def get_weight(self, model):
        with torch.no_grad():
            state = model.state_dict()
            weight_flatten_tensor = torch.Tensor(sum(self.weights_num_list)).to(self.arg.device)
            start_index = 0
            for i,[_, v] in zip(range(len(self.weights_num_list)), state.items()):
                weight_flatten_tensor[start_index:start_index+self.weights_num_list[i]] = v.view(1, -1)
                start_index += self.weights_num_list[i]
            return weight_flatten_tensor
        
    def _get_weight_info(self, ):
        self.weights_key_list = []
        self.weights_size_list = []
        self.weights_num_list = []
        state = self.model.state_dict()
        for k, v in state.items():
            shape = list(v.size())
            self.weights_key_list.append(k)
            self.weights_size_list.append(shape)
            if len(shape) > 0:
                num_w = reduce(lambda x, y: x * y, shape)
            else:
                num_w=0
            self.weights_num_list.append(num_w)

class PraVFed_Strategy:
    def __init__(self, arg, train_loader, model):
        self.device = arg.device
        self.args = arg

    def add_noise_with_dp(self, vector, epsilon, class_number):
        # 计算隐私预算
        epsilon = torch.tensor(epsilon)
        delta = torch.tensor(1e-5)
        sensitivity = 1.0
        scale = sensitivity / epsilon
        noise = torch.tensor(np.random.laplace(0, scale, size=vector.size()), dtype=torch.float32)
        noise = noise.to(self.device)
        vector = vector.to(self.device)
        noisy_vector = vector + noise
        noisy_vector = torch.clamp(noisy_vector, 0, class_number)
        return noisy_vector.long()

    def weight_aggregation(self, weight_a, local_embedding):
        w = sum(weight_a)
        global_embedding = []
        for i in range(len(local_embedding)):
            if w != 0:
                ge = (weight_a[i] / w) * local_embedding[i]
            else:
                ge = torch.tensor(0)
            global_embedding.append(ge)
        return sum(global_embedding)


# class FedGPT_Strategy:
#     def __init__(self, arg):
#         self.arg = arg
#         self.model_type = "imagenet_sup_rn18"
#         self.model_transfer_type = 'prompt'
#         self.model_prompt_location = 'below'
#         self.model_prompt_initiation = 'random'
#         self.model_prompt_num_tokens = 6
#         self.classes = arg.num_class
#         self.n_selected_clients = self.arg.num_client
#         self.ratio = 0.5
#         self.data_cropsize = 224
#         self.mlp_dimension = [512]

#     def T_SVD(self, round, Y, k = 7):
#         # if round>25:
#         #     k = 6

#         [n1, n2, n3] = Y.shape
#         XX = torch.complex(torch.empty(size= Y.shape),torch.empty(size= Y.shape)).cuda()
#         X = torch.fft.fft(Y)

#         U, S, V = torch.svd(X[:,:,0])
#         # print(U,S,V)
#         # print("rank_before = {}".format(len(S)))
#         S = S.type(torch.complex64)
#         if k>=1:
#             S = torch.diag(S[0:k])
#             XX[:,:,0]  = torch.matmul(torch.matmul(U[:,0:k], S), V[:,:k].T)

#         if n3%2==0:
#             halfn3 = int(n3/2)
#         else:
#             halfn3 = int(n3/2)+1

#         for i in range(1,halfn3):
#             U, S, V = torch.svd(X[:,:,i])
#             S = S.type(torch.complex64)
#             if k>=1:
#                 S = torch.diag(S[0:k])
#                 XX[:,:,i] = torch.matmul(torch.matmul(U[:,0:k], S), V[:,:k].T)
            
#             XX[:,:,n3-i] = XX[:,:,i].conj()

#         if n3%2 == 0:
#             i = halfn3
#             U, S, V = torch.svd(X[:,:,i])
#             S = S.type(torch.complex64)
#             if k>=1:
#                 S = torch.diag(S[0:k])
#                 XX[:,:,i] = torch.matmul(torch.matmul(U[:,0:k], S), V[:,:k].T)

#         XX = torch.fft.ifft(XX).real
#         # XX[XX<0]=0
#         # print("rank_after = {}".format(k))
#         return XX


    