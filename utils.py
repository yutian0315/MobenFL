import numpy as np
import scipy.sparse as sp
from scipy.special import softmax
import sklearn
from sklearn.metrics import roc_curve, auc
import matplotlib.pyplot as plt
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torch import nn
from concurrent.futures import ThreadPoolExecutor  
from PIL import Image  
from tqdm import tqdm  
import os  
# import concurrent
import pandas as pd

def dirichlet_distribution_split(df, num_classes, num_clients, alpha, seed=0):
    """
    使用狄利克雷分布将数据集划分给多个客户端，确保每个客户端包含所有类别的数据。
    
    参数:
    df (pd.DataFrame): 数据集的DataFrame，包含 'image_path' 和 'label' 列。
    num_classes (int): 数据集中类别的数量。
    num_clients (int): 客户端的数量。
    alpha (float): 狄利克雷分布的浓度参数。
    seed (int): 随机数生成的种子。
    
    返回:
    list of lists: 每个子列表包含分配给每个客户端的样本索引。
    """
    
    np.random.seed(seed)  # 设置随机种子以确保结果可重复
    
    # 初始化存储每个客户端数据索引的列表
    client_data_indices = [[] for _ in range(num_clients)]
    
    # 初始化存储每个类别数据索引的列表
    class_data_indices = [[] for _ in range(num_classes)]
    
    # 填充 class_data_indices 列表
    for idx, label in enumerate(df['label']):
        class_data_indices[label].append(idx)
    
    # 确保每个客户端至少有一个样本来自每个类别
    for k in range(num_classes):
        np.random.shuffle(class_data_indices[k])  # 打乱当前类别的样本顺序
        for i in range(num_clients):
            if class_data_indices[k]:
                client_data_indices[i].append(class_data_indices[k].pop())
    
    # 对每个类别的剩余数据进行分配
    for k in range(num_classes):
        if len(class_data_indices[k]) == 0:
            continue
        # 为当前类别生成狄利克雷分布
        proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
        # 根据生成的分布将剩余样本分配给每个客户端
        for i in range(num_clients):
            # 设置种子以确保类别和客户端级别的结果可重复
            np.random.seed(seed + k * num_clients + i)
            num_samples_for_client = int(proportions[i] * len(class_data_indices[k]))
            
            # 确保分配给客户端的样本数量不超过剩余样本数量
            if num_samples_for_client > len(class_data_indices[k]):
                num_samples_for_client = len(class_data_indices[k])
            
            # 为当前客户端随机选择样本
            if num_samples_for_client > 0:
                selected_indices = np.random.choice(class_data_indices[k], num_samples_for_client, replace=False)
                client_data_indices[i].extend(selected_indices)
                
                # 从当前类别的列表中移除已分配的样本
                class_data_indices[k] = np.setdiff1d(class_data_indices[k], selected_indices)
    
    return client_data_indices


# def dirichlet_distribution_split(df, num_classes, num_clients, alpha, seed=0):
#     """
#     使用狄利克雷分布将数据集划分给多个客户端。

#     参数:
#     df (pd.DataFrame): 数据集的DataFrame，包含 'image_path' 和 'label' 列。
#     num_classes (int): 数据集中类别的数量。
#     num_clients (int): 客户端的数量。
#     alpha (float): 狄利克雷分布的浓度参数。
#     seed (int): 随机数生成的种子。

#     返回:
#     list of lists: 每个子列表包含分配给每个客户端的样本索引。
#     """
    
#     np.random.seed(seed)  # 设置随机种子以确保结果可重复
    
#     # 初始化存储每个客户端数据索引的列表
#     client_data_indices = [[] for _ in range(num_clients)]
    
#     # 初始化存储每个类别数据索引的列表
#     class_data_indices = [[] for _ in range(num_classes)]
    
#     # 填充 class_data_indices 列表
#     for idx, label in enumerate(df['label']):
#         class_data_indices[label].append(idx)
    
#     # 对每个类别的数据进行分配
#     for k in range(num_classes):
#         # 为当前类别生成狄利克雷分布
#         proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
#         # 根据生成的分布将样本分配给每个客户端
#         for i in range(num_clients):
#             # 设置种子以确保类别和客户端级别的结果可重复
#             np.random.seed(seed + k * num_clients + i)
#             num_samples_for_client = int(proportions[i] * len(class_data_indices[k]))
            
#             # 确保分配给客户端的样本数量不超过剩余样本数量
#             if num_samples_for_client > len(class_data_indices[k]):
#                 num_samples_for_client = len(class_data_indices[k])
            
#             # 为当前客户端随机选择样本
#             selected_indices = np.random.choice(class_data_indices[k], num_samples_for_client, replace=False)
#             client_data_indices[i].extend(selected_indices)
            
#             # 从当前类别的列表中移除已分配的样本
#             class_data_indices[k] = np.setdiff1d(class_data_indices[k], selected_indices)
    
#     return client_data_indices

# def dirichlet_distribution_split(dataset, num_classes, num_clients, alpha, seed=0):

#     # 初始化类别分布列表
#     client_data_indices = [[] for _ in range(num_clients)]
    
#     # 获取数据集中每个类别的索引
#     class_data_indices = [[] for _ in range(num_classes)]
#     for idx, (_, label) in enumerate(dataset):
#         class_data_indices[label].append(idx)
    
#     for k in range(num_classes):
#         # 对每个类别使用狄利克雷分布生成客户端分布
#         proportions = np.random.dirichlet(np.repeat(alpha, num_clients))
        
#         # 根据生成的分布分配样本
#         for i in range(num_clients):
#             # 设置类别级别的种子
#             np.random.seed(seed + k * num_clients + i)  # 每个类别、每个客户端不同的种子
#             num_samples_for_client = int(proportions[i] * len(class_data_indices[k]))
#             selected_indices = np.random.choice(class_data_indices[k], num_samples_for_client, replace=False)
#             client_data_indices[i].extend(selected_indices)
#             # 从class_data_indices[k]中移除已分配的样本
#             class_data_indices[k] = np.setdiff1d(class_data_indices[k], selected_indices)
    
#     return client_data_indices

# # 定义一个函数来处理图像和标签  
# def process_image_with_label(image_label_tuple):  
#     image_path, label = image_label_tuple  
#     try:  
#         image = Image.open(image_path)  
#         # 这里可以添加更多的图像处理步骤  
#         # ...  
#         return image, label  
#     except Exception as e:   
  
# # 使用多线程处理图像  
# def load_images_with_labels_and_threads(image_label_tuples, max_workers=os.cpu_count()):  
#     images_with_labels = []  
#     with ThreadPoolExecutor(max_workers=max_workers) as executor:  
#         future_to_image_label = {executor.submit(process_image_with_label, image_label_tuple): image_label_tuple for image_label_tuple in image_label_tuples}  
#         for future in tqdm(concurrent.futures.as_completed(future_to_image_label), total=len(image_label_tuples)):  
#             image, label = future.result()  
#             if image is not None:  
#                 images_with_labels.append((image, label)) 
#             del image
#     return images_with_labels  

def calculate_accuracy(fx, y):
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = 100.00 *correct.float()/preds.shape[0]
    return acc


def preprocess_features(features):
    """Row-normalize feature matrix """
    rowsum = np.array(features.sum(1))
    r_inv = np.power(rowsum, -1).flatten()
    r_inv[np.isinf(r_inv)] = 0.
    r_mat_inv = sp.diags(r_inv)
    features = r_mat_inv.dot(features)
    return features


def metric(preds, labels):
    # preds, labels----Tensor类型

    pred_label = preds.max(1, keepdim=True)[1].cpu().numpy()
    label = labels.cpu().numpy()
    pred_proba = preds.detach().cpu().numpy()
    result = []
    acc = sklearn.metrics.accuracy_score(label, pred_label)
    AUC = sklearn.metrics.roc_auc_score(np.eye(2)[label], pred_proba)
    fpr, tpr, thresholds = roc_curve(label, pred_proba[:, 1], pos_label=1)
    # t = auc(fpr,tpr)
    f1 = sklearn.metrics.f1_score(label, pred_label)
    cm = sklearn.metrics.confusion_matrix(label, pred_label)
    # recall = sklearn.metrics.recall_score(labels, preds)
    sen = cm[1][1] / (cm[1][1] + cm[1][0])
    spe = cm[0][0] / (cm[0][0] + cm[0][1])

    result.append(acc)
    result.append(AUC)
    result.append(sen)
    result.append(spe)
    result.append(f1)

    return result

def print_metric(result_list):
    # 一次kfold实验的结果
    acc_list = []
    auc_list = []
    sen_list = []
    spe_list = []
    f1_list = []

    for fold in result_list:
        acc_list.append(fold[0])
        auc_list.append(fold[1])
        sen_list.append(fold[2])
        spe_list.append(fold[3])
        f1_list.append(fold[4])

    print("ACC: {:.2f} ± {:.2f}".format(np.mean(acc_list) * 100, np.std(acc_list) * 100))
    print("AUC: {:.2f} ± {:.2f}".format(np.mean(auc_list) * 100, np.std(auc_list) * 100))
    print("SEN: {:.2f} ± {:.2f}".format(np.mean(sen_list) * 100, np.std(sen_list) * 100))
    print("SPE: {:.2f} ± {:.2f}".format(np.mean(spe_list) * 100, np.std(spe_list) * 100))
    print("F1: {:.2f} ± {:.2f}".format(np.mean(f1_list) * 100, np.std(f1_list) * 100))

    return (np.mean(acc_list) * 100,
            np.mean(auc_list) * 100,
            np.mean(sen_list) * 100,
            np.mean(spe_list) * 100,
            np.mean(f1_list) * 100)
def integrate_metric(result_list):
    # 将多个result去评价到一个result
    acc = 0
    auc = 0
    sen = 0
    spe = 0
    f1 = 0

    for result in result_list:
        acc += result[0]
        auc += result[1]
        sen += result[2]
        spe += result[3]
        f1 += result[4]

    list_len = len(result_list)
    final_result = []
    final_result.append(acc / list_len)
    final_result.append(auc / list_len)
    final_result.append(sen / list_len)
    final_result.append(spe / list_len)
    final_result.append(f1 / list_len)

    return final_result


import torch


def add_gaussian_noise(t, mean=0, std=0.01):
    """
    在输入的张量上添加高斯噪声，返回带有噪声的张量。

    Args:
        tensor (torch.Tensor): 输入的张量。
        mean (float): 高斯分布的均值，默认为0。
        std (float): 高斯分布的标准差，默认为0.1。

    Returns:
        torch.Tensor: 带有高斯噪声的张量。
    """
    noise = torch.randn(t.size()) * std + mean
    noisy_tensor = t + noise.to('cuda')
    return noisy_tensor

def Adj(self, x, Type='N'):
    if Type == 'N':
        x_norm = F.normalize(x, dim=-1)
        adj = torch.matmul(x_norm, x_norm.T)
    elif Type == 'G':
        x = x.unsqueeze(dim=1) - x.unsqueeze(dim=0)
        x = torch.pow(x, 2)
        adj = torch.sum(x, dim=-1)
        sigma = adj.mean()
        adj = torch.exp(- adj / sigma)
    return adj

# Custom dataset prepration in Pytorch format
class TensorData(Dataset):
    def __init__(self, data, label, transform=None):
        self.data = data
        self.label = label
        self.transform = transform

    def __len__(self):
        return len(self.label)

    def __getitem__(self, index):
        X = self.data[index]
        y = self.label[index]

        if self.transform:
            X = self.transform(X)

        return X, y

def calculate_accuracy(fx, y):
    preds = fx.max(1, keepdim=True)[1]
    correct = preds.eq(y.view_as(preds)).sum()
    acc = correct.float() / preds.shape[0]
    return acc

# 模型参数初始化
def init_params(module):
    if isinstance(module, nn.Linear):
        module.weight.data.normal_(mean=0.0, std=0.01)
        if module.bias is not None:
            module.bias.data.zero_()

from scipy.spatial import distance

# 高斯距离构图 numpy
def Gaussi_Graph(data):
    distv = distance.pdist(data, metric='euclidean')
    # Convert to a square symmetric distance matrix
    dist = distance.squareform(distv)
    sigma = np.mean(dist)
    # Get affinity from similarity matrix
    sparse_graph = np.exp(- dist ** 2 / (2 * sigma ** 2))

    return sparse_graph


from torch.nn import init
#define the initial function to init the layer's parameters for the network
def weigth_init(m):
    if isinstance(m, nn.Conv2d):
        init.xavier_uniform_(m.weight.data)
        init.constant_(m.bias.data,0.1)
    elif isinstance(m, nn.BatchNorm2d):
        m.weight.data.fill_(1)
        m.bias.data.zero_()
    elif isinstance(m, nn.Linear):
        m.weight.data.normal_(0,0.01)
        m.bias.data.zero_()

# t-test 特征选择
def feature_select_t(Data, label, train_index, k):
    print("特征选择...")
    from scipy import stats
    train_feature = Data[train_index]
    zeros = (label[train_index] == 0)
    ones = (label[train_index] == 1)
    pvalue_list = []
    from tqdm import tqdm
    for i in tqdm(range(train_feature.shape[1])):
        hc_data = train_feature[:,i][zeros]
        asd_data = train_feature[:,i][ones]
        pvalue = stats.ttest_ind(hc_data,asd_data)[1]
        pvalue_list.append(pvalue)
    sort_index = np.argsort(pvalue_list)
    # feat_test = Data[:, sort_index[:k]]
    return sort_index[:k]

# 修改字体颜色
def prRed(skk):  return "\033[91m {}\033[00m" .format(skk)
def prGreen(skk): return "\033[92m {}\033[00m" .format(skk)


# 计算多分类AUC
def multiclass_auc(predictions, labels):
    import torch
    from sklearn.metrics import roc_auc_score
    from scipy.special import softmax
    # 假设 predictions 是一个张量，每一行代表一个样本的预测概率分布，每一列代表一个类别的预测概率
    # labels 是真实的类别标签张量，每个元素代表一个样本的真实类别
    # 假设 predictions 和 labels 的形状都是 (n_samples, n_classes)
    # 将 predictions 和 labels 转换为 numpy 数组

    predictions_np = predictions.cpu().detach().numpy()
    labels_np = labels.cpu().detach().numpy()
    predictions_np = softmax(predictions_np, axis=1)
    multi_class_auc = roc_auc_score(labels_np, predictions_np, multi_class='ovr')
    return multi_class_auc


    # 计算每个类别的 ROC 曲线和 AUC 值
    # auc_scores = []
    # for i in range(predictions_np.shape[1]):
    #     auc_score = roc_auc_score(labels_np[:, i], predictions_np[:, i])
    #     auc_scores.append(auc_score)
    # # 计算多分类 AUC，取所有类别的 AUC 值的平均值
    # multi_class_auc = torch.tensor(auc_scores).mean()
    # return multi_class_auc
    # print("Multi-class AUC:", multi_class_auc.item())

def multiclass_precision(predictions, labels):
    import torch
    from sklearn.metrics import precision_score
    # 模拟数据
    # y_true = torch.tensor([0, 1, 2, 0, 1, 2])  # 真实标签
    # y_pred_prob = torch.tensor([
    #     [0.9, 0.1, 0.0],  # 预测概率（第一行表示类别0的概率，第二行表示类别1的概率，第三行表示类别2的概率）
    #     [0.3, 0.6, 0.1],
    #     [0.2, 0.2, 0.6],
    #     [0.8, 0.1, 0.1],
    #     [0.1, 0.7, 0.2],
    #     [0.2, 0.3, 0.5]
    # ])
    # 将概率转换为类别标签
    _, y_pred = torch.max(predictions, 1)
    # 计算精确率
    precision = precision_score(labels.numpy(), y_pred.numpy(), average=None, zero_division=1)
    return precision.mean()
    #
    # print("各类别精确率:", precision)
    # print("平均精确率:", precision.mean())

def multiclass_recall(predictions, labels):
    import torch
    from sklearn.metrics import recall_score

    # 模拟数据
    # y_true = torch.tensor([0, 1, 2, 0, 1, 2])  # 真实标签
    # y_pred_prob = torch.tensor([
    #     [0.9, 0.1, 0.0],  # 预测概率（第一行表示类别0的概率，第二行表示类别1的概率，第三行表示类别2的概率）
    #     [0.3, 0.6, 0.1],
    #     [0.2, 0.2, 0.6],
    #     [0.8, 0.1, 0.1],
    #     [0.1, 0.7, 0.2],
    #     [0.2, 0.3, 0.5]
    # ])
    # 将概率转换为类别标签
    _, y_pred = torch.max(predictions, 1)
    # 计算召回率
    recall = recall_score(labels, y_pred, average=None)
    return recall.mean()
    #
    # print("各类别精确率:", precision)
    # print("平均精确率:", precision.mean())

def multiclass_f1(predictions, labels):
    import torch
    from sklearn.metrics import f1_score
    # 将概率转换为类别标签
    _, y_pred = torch.max(predictions, 1)
    # 计算召回率
    f1 = f1_score(labels, y_pred, average=None)
    return f1.mean()
    #
    # print("各类别精确率:", precision)
    # print("平均精确率:", precision.mean())


# 计算数据集的多分类不平衡比
def calc_GIR(class_counts):
    # 假设类别数量为5，每个类别的样本数量分别为
    # class_counts = np.array([100, 200, 50, 300, 150])
    # 计算总样本数量
    # total_samples = class_counts.sum()
    # 计算每个类别的不平衡比
    K = len(class_counts)
    max_count = class_counts.max()
    GIR = (1 / K) * np.sum(max_count / class_counts)
    return GIR

from prettytable import PrettyTable
# 定义一个自定义函数，用于格式化帮助信息，并显示运行时的实际值
def print_args_table(parser, args):
    # 创建 PrettyTable 对象
    table = PrettyTable()
    table.field_names = ["Option", "Description", "Value", "Type"]

    # 遍历 parser 中的所有 actions，填充表格
    for action in parser._actions:
        # 获取选项字符串
        option_string = ', '.join(action.option_strings) if action.option_strings else action.dest
        
        # 获取帮助描述
        description = action.help if action.help else 'No description provided'
        
        # 获取实际值，如果没有指定值，则使用默认值
        actual_value = getattr(args, action.dest, action.default)
        
        # 获取参数类型
        param_type = action.type.__name__ if action.type else 'str'
        
        # 添加一行数据
        table.add_row([option_string, description, actual_value, param_type])

    # 打印表格形式的帮助信息
    print(f"Usage: {parser.prog} [options]\n")
    print(parser.description)
    print(table)


# 添加高斯噪声到模型参数
def add_noise_to_parameters(model, noise_scale=0.1):
    with torch.no_grad():
        for param in model.parameters():
            noise = torch.randn_like(param) * noise_scale
            param.add_(noise)


def record_experiment_results_csv(filename, result_list):
    """
    记录实验结果到 CSV 文件（自动处理 tensor 类型数据）
    
    参数:
        filename (str): CSV 文件名（如 "experiment_results.csv"）
        results_dict (dict): 包含实验结果的字典，键为列名，值为对应的值
                            应该包含: acc, auc, spe, sen, f1, 参数1, 参数2
                            值可以是 tensor 或普通 Python 类型
    """
    # 定义列的顺序
    columns = ['acc', 'auc', 'spe', 'sen', 'f1', 'dp_ns', 'epoch']
    
    # 提取 tensor 的标量值（如果是 tensor）
    processed_results = []
    for value in result_list:
        if isinstance(value, torch.Tensor):
            processed_results.append(value.item())  # 提取标量值
        else:
            processed_results.append(value)  # 普通 Python 类型
    
    # 转换为字典格式（便于 pandas 处理）
    result_dict = {col: [val] for col, val in zip(columns, processed_results)}
    
    # 检查文件是否存在
    if os.path.exists(filename):
        # 读取现有数据并追加新行
        df = pd.read_csv(filename)
        new_row = pd.DataFrame(result_dict)
        df = pd.concat([df, new_row], ignore_index=True)
    else:
        # 创建新 DataFrame
        df = pd.DataFrame(result_dict)
    
    # 保存到 CSV（不保留索引列）
    df.to_csv(filename, index=False)