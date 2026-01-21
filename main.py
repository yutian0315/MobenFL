import datetime
import argparse
import random
import numpy as np
import torch
import os.path
from sklearn.model_selection import StratifiedKFold
# import torch_geometric as tg
import copy
from utils import *
from torch.utils.data import DataLoader, Dataset
from sklearn.metrics import roc_curve, auc
from models.ServerModel import Server
from models.ClientModel import Client
import pandas as pd
from tqdm import tqdm
import progressbar
import logging
import datetime
import time

class OptInit():
    def __init__(self):
        parser = argparse.ArgumentParser(description='PyTorch implementation of FL_MIA')
        parser.add_argument('--client_lr', default=0.0001, type=float, help='initial client learning rate')
        parser.add_argument('--client_wd', default=0.0001, type=float, help='initial client weight decay')
        parser.add_argument('--epoch', default=300, type=int, help='number of epochs for training')
        parser.add_argument('--num_client', default=5, type=int, help='number of client')
        parser.add_argument('--local_ep', default=1, type=int, help='number of client')
        parser.add_argument('--MaxEpoch', default=10, type=int, help='number of client')
        parser.add_argument('--num_class', default=5, type=int, help='number of class')
        parser.add_argument('--batch_size', default=128, type=int, help='number of batch_size')
        parser.add_argument('--momentum', default=0.9, type=float, help='momentum of SGD')
        parser.add_argument('--num_workers', type=int, default=4, help='num_workers')
        parser.add_argument('--resize', type=int, default=224, help='')
        parser.add_argument('--optimizer', default='Adam', type=str, help='Adam, SGD')
        parser.add_argument('--load', type=str, default='disk', help='disk, mem1, mem2')
        parser.add_argument('--noiid', default=False, type=bool, help='True, False')
        parser.add_argument('--personnal', default=False, type=bool, help='True, False')
        parser.add_argument('--secure', default='no', type=str, help='no, dp, False')
        parser.add_argument('--dp_ns', default=0.01, type=float, help='noise scale')
        parser.add_argument('--alpha', default=0.5, type=float, help='noiid scale')
        parser.add_argument('--client_model', default='Resnet18', type=str, help='Resnet18, Resnet34, Resnet50, DigitModel, DenseNet121')
        # 'Blood, HAM10000, COVIDxCXR-4, Retinopathy, OrganAMNIST, OCTMNIST, TissueMNIST, PathMNIST, NCT-CRC-HE-100K, ChestXray, LIMUC, BRACS, KneeXray, ADNI, ABIDE, PPMI
        # Papilledema ODIR GBM, Arthrosis ASDFace
        parser.add_argument('--dataset', type=str, default='ADNI', help='Medical Datasets')
        # 'FedAvg, FedBN, FedCD, FedProx, FLOP, FedNP, RFLM, HarmoFL, FedALA, ProxyFL, FedGH, FCCL, GPFL, PGFed, TurboSVM', 'FedDecorr', 'MOON', 'FedAu', 'PraVFed'
        parser.add_argument('--method', type=str, default='FedNPH', help='FL methods')
        parser.add_argument('--seed', type=int, default=0, help='random seed to set')
        parser.add_argument('--log_path', type=str, default='./results')
        args = parser.parse_args()
        args.time = datetime.datetime.now().strftime("%y_%m_%d_%H_%M_%S")
        args.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.args = args
        self.parser = parser

    def initialize(self):
        self.set_seed(self.args.seed)
        return self.args

    def set_seed(self, seed=1000):
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def main(dataset_train, dataset_test, dict_users, dict_users_test, args):
    # 创建一个自定义的日志记录器

    logger = logging.getLogger('my_logger')
    logger.setLevel(logging.INFO)

    # 创建一个文件处理器，并将其添加到日志记录器中
    result_dict = os.path.join(args.log_path, f'{args.method}-{args.dataset}')
    if not os.path.exists(result_dict):
        os.mkdir(result_dict)
    current_datetime = datetime.datetime.now()
    current_datetime_str = current_datetime.strftime("%Y%m%d%H%M")
    filename = os.path.join(result_dict, f'metric{current_datetime_str}')
    file_handler = logging.FileHandler(filename)
    logger.addHandler(file_handler)
    # 记录日志消息
    logger.info("Start Train:========================>")
    start_time = time.time()
    # criterion = nn.CrossEntropyLoss()
    # 创建服务器端
    server = Server(args)
    w_glob_client = server.server_model.state_dict()
    # 创建客服端, 初始化客户端
    client_list = []
    for idx in range(args.num_client):
        train_idx = list(dict_users[idx])
        test_idx = list(dict_users_test[idx])
        client = Client(None, idx, args, dataset_train=dataset_train, dataset_test = dataset_test, idxs_train = train_idx, idxs_test = test_idx)
        client_list.append(client)
        # 初始化客户端模型
        client.model.load_state_dict(w_glob_client)

    for iter in range(args.epoch):
        # print(f"Epoch {iter}:\t", end='')
        # frac = 1
        # m = max(int(frac * args.num_client), 1)
        # idxs_users = np.random.choice(range(args.num_client), m, replace=False)
        w_client = []

        all_bar = progressbar.ProgressBar(
            widgets=[f'Epoch {iter + 1}/{args.epoch}: ', progressbar.Percentage(), ' ', progressbar.Bar(), ' ',
                     progressbar.Timer(), ' ', progressbar.DynamicMessage('Train_Avg_Acc'), progressbar.DynamicMessage('EealyStopCounter') ],
            fill='*', redirect_stdout=True, max_value=args.num_client)

        # 训练
        # for idx in progressbar.progressbar(range(args.num_client), prefix=f"epoch {iter}:", fill='*', redirect_stdout=True):
        logger.info(f"Epoch:{iter}")

        if args.method == "FCCL":
            server.FCCL(w_client, client_list)
        elif args.method == "PGFed":
            pass
        for idx in all_bar(range(args.num_client)):
            # 取客户端
            cur_client = client_list[idx]
            # 客户端训练返回模型权重
            client_weight = cur_client.train(server)
            # 收集所有客户端的权重
            w_client.append(client_weight)
            Train_Avg_Acc = sum([client_list[i].train_acc for i in range(args.num_client)])*1.0 / (idx+1)
            Train_Avg_Loss = sum([client_list[i].train_loss for i in range(args.num_client)])*1.0 / (idx+1)
            # print(Train_Avg_Acc)
            # print(str(Train_Avg_Acc))
            logger.info(f"Client:{idx}, acc={cur_client.train_acc}")
            all_bar.update(idx, Train_Avg_Acc=str(Train_Avg_Acc), EealyStopCounter=str(server.counter))

        # 早停策略
        Stop = server.EarlyStoping(Train_Avg_Loss)
        if Stop: break


        # encrypted_params_list = []
        # context = setup_ckks_context()
        if args.secure == 'dp':
            for idx in range(args.num_client):
                cur_client = client_list[idx]
                add_noise_to_parameters(cur_client.model, noise_scale=args.dp_ns)


        # elif args.secure == 'he':
            
        #     for idx in range(args.num_client):
        #         cur_client = client_list[idx]
        #         # 加密训练后的参数
        #         encrypted_params = encrypt_model_params(context, cur_client.model)
        #         encrypted_params_list.append(encrypted_params)

        # 聚合
        if args.method == "FedBN":
            w_glob_client, w_client = server.FedBN(server.server_model.state_dict(), w_client, args.num_client)
        elif args.method in ("FedAvg", "FedProx", "HarmoFL", "FedDecorr" ,"MOON"):
            server.beforeTrainModel.load_state_dict(w_glob_client) # 保存聚合之前的模型全局模型权重
            w_glob_client = server.FedAvg(w_client)
            # encrypted_avg = server.aggregate_encrypted_params(encrypted_params_list)
            # w_glob_client = decrypt_to_model(context, encrypted_avg, server.model)

        elif args.method == "FedCD":
            w_glob_client = server.FedCD(w_client, client_list)
        elif args.method == "FLOP":
            w_client = server.FLOP(w_client, client_list)
        elif args.method == "FedNP" or args.method == "FedNPH":
            w_glob_client = server.FedNP(w_client)
        elif args.method == "RFLM":
            w_glob_client = server.RFLM(w_client, client_list)
        elif args.method == "FedALA":
            w_client = server.FedALA(w_client, client_list)
        elif args.method == "ProxyFL":
            w_client = server.ProxyFL(w_client, client_list)
        elif args.method == "FedGH":
            w_client = server.FedGH(w_client, client_list)
        elif args.method == "FCCL":
            w_client = None
        elif args.method == "GPFL":
            w_client = server.GPFL(w_client, client_list)
        elif args.method == "PGFed":
            w_client = server.PGFed(w_client, client_list)
        elif args.method == "TurboSVM":
            w_glob_client = server.TurboSVM(w_client, client_list, iter)
        elif args.method == "FedAu":
            w_glob_client = server.FedAu(w_client, client_list)
        elif args.method == "PraVFed":
            server.PraVFed(w_client, client_list)
        # elif args.method == "FedGPT":
        #     w_glob_client = server.FedGPT(w_client, client_list, iter)
        if w_client == None: continue
        # 客户端加载权重
        for idx in range(args.num_client):
            if args.personnal == False:
                client_list[idx].update_model(w_glob_client, Stop, server.counter)
            else:
                # 分别加载对应客户端参数()
                client_list[idx].update_model(w_client[idx], Stop, server.counter)
    logger.info("Start Test:========================>")
    # 测试
    all_metrics = []
    for idx in tqdm(range(args.num_client), desc="client evaluate:", ):
        # 取客户端
        cur_client = client_list[idx]
        # 客户端测试
        cur_client.evaluate()
        # 计算指标
        metrics = cur_client.calc_metric()
        all_metrics.append(metrics)
        cur_client.save_model(result_dict)
    # 输出指标
    acc_list = []
    auc_list = []
    pre_list = []
    rec_list = []
    f1_list = []
    for idx, metric in enumerate(all_metrics):
        # 取客户端
        print(f"client {idx}: ACC:{metric[0]}, AUC:{metric[1]}, Precision:{metric[2]}, Recall:{metric[3]}, F1:{metric[4]}")
        logger.info(f"client {idx}: ACC:{metric[0]}, AUC:{metric[1]}, Precision:{metric[2]}, Recall:{metric[3]}, F1:{metric[4]}")
        acc_list.append(metric[0].item())
        auc_list.append(metric[1].item())
        pre_list.append(metric[2].item())
        rec_list.append(metric[3].item())
        f1_list.append(metric[4].item())
    print("ACC: {:.2f} ± {:.2f}".format(np.mean(acc_list)* 100, np.std(acc_list)* 100))
    print("AUC: {:.2f} ± {:.2f}".format(np.mean(auc_list) * 100, np.std(auc_list) * 100))
    print("Precision: {:.2f} ± {:.2f}".format(np.mean(pre_list) * 100, np.std(pre_list) * 100))
    print("Recall: {:.2f} ± {:.2f}".format(np.mean(rec_list) * 100, np.std(rec_list) * 100))
    print("F1: {:.2f} ± {:.2f}".format(np.mean(f1_list) * 100, np.std(f1_list) * 100))
    logger.info("Hyper Param:========================")
    logger.info(args)
    logger.info("ACC: {:.2f} ± {:.2f}".format(np.mean(acc_list)* 100, np.std(acc_list)* 100))
    logger.info("AUC: {:.2f} ± {:.2f}".format(np.mean(auc_list) * 100, np.std(auc_list) * 100))
    logger.info("Precision: {:.2f} ± {:.2f}".format(np.mean(pre_list) * 100, np.std(pre_list) * 100))
    logger.info("Recall: {:.2f} ± {:.2f}".format(np.mean(rec_list) * 100, np.std(rec_list) * 100))
    logger.info("F1: {:.2f} ± {:.2f}".format(np.mean(f1_list) * 100, np.std(f1_list) * 100))
    end_time = time.time()
    execution_time = end_time - start_time
    logger.info("程序运行时间:{:.2f}秒".format(execution_time))

    # 超参数性能记录
    hypermetric = []
    hypermetric.append(np.mean(acc_list))
    hypermetric.append(np.mean(auc_list))
    hypermetric.append(np.mean(pre_list))
    hypermetric.append(np.mean(rec_list))
    hypermetric.append(np.mean(f1_list))
    hypermetric.append(args.local_ep)
    hypermetric.append(args.batch_size)
    record_experiment_results_csv(f"param_results/hyper_{args.method}_{args.dataset}.csv", hypermetric)

if __name__ == "__main__":

    from dataloders import get_dataloader
    import platform
    #  参数初始化
    opt = OptInit()
    opt.initialize()
    system_name = platform.system()

    if system_name == "Windows":
        ROOT = "D:\data"
    else:
        # ROOT = "/home/mjb/data/"
        ROOT = "/dataset/mjb/"

    print_args_table(opt.parser, opt.args)
    dataset_train, dataset_test, dict_users, dict_users_test, other = get_dataloader(ROOT, opt.args)
    opt.args.num_class = other['num_class']
    main(dataset_train, dataset_test, dict_users, dict_users_test, opt.args)
    print("finish")