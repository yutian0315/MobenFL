import pandas as pd
import os
from tqdm import tqdm
from torch.utils.data import DataLoader, Dataset
from sklearn.model_selection import train_test_split
from torchvision import transforms, datasets
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Subset
from sklearn.model_selection import StratifiedShuffleSplit
from utils import calc_GIR, dirichlet_distribution_split
import nibabel as nib

def dataset_iid(dataset, num_users):
    num_items = int(len(dataset) / num_users)
    dict_users, all_idxs = {}, [i for i in range(len(dataset))]
    for i in range(num_users):
        dict_users[i] = set(np.random.choice(all_idxs, num_items, replace=False))
        all_idxs = list(set(all_idxs) - dict_users[i])
    return dict_users

def FileType(image_path):
    # 根据文件扩展名判断文件类型
    _, file_extension = os.path.splitext(image_path)
    if file_extension.lower() in ['.png', '.jpg', '.jpeg', '.bmp', '.tiff', '.tif']:
        return 'image'
    elif file_extension.lower() in ['.nii', '.gz']:
        return 'nii'
    elif file_extension.lower() in ['.npy']:
        return 'npy'
    else:
        raise ValueError(f"Unsupported file extension: {file_extension}")

class CustomData_disk(Dataset):
    def __init__(self, df, transform=None, args=None):
        self.df = df
        self.transform = transform
        self.args = args

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        image_path = self.df['image_path'][idx]
        if FileType(image_path) == 'image':
            X = Image.open(image_path).convert('RGB')
        elif FileType(image_path) == 'nii':
            nii_image = nib.load(image_path)
            if len(nii_image.get_fdata().shape) == 4:
                X = np.squeeze(nii_image.get_fdata(), axis=3)
            else: X = nii_image.get_fdata()
            X = ((X / X.max()) * 255).astype(np.uint8)
            X = Image.fromarray(X)
        elif FileType(image_path) == 'npy':
            X = np.load(image_path)
            X = ((X / X.max()) * 255).astype(np.uint8)
            X = Image.fromarray(X)

        X = X.resize((self.args.resize, self.args.resize))
        y = torch.tensor(int(self.df['label'][idx]))
        if self.transform:
            X = self.transform(X)
        return X, y
    

class CustomData_mem1(Dataset):
    def __init__(self, df, transform=None, args=None):
        self.df = df
        self.args = args
        self.transform = transform
        # 扫描数据到内存
        self.image_list = [0 for _ in range(len(self.df))]
        self.load_memory = np.random.choice([False], size=len(self.df))
    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        if self.load_memory[idx] == False:
            # X = Image.open(self.df['image_path'][idx]).convert('RGB')
            image_path = self.df['image_path'][idx]
            if FileType(image_path) == True:
                X = Image.open(image_path).convert('RGB')
            elif FileType(image_path) == 'nii':
                nii_image = nib.load(image_path)
                if len(nii_image.get_fdata().shape) == 4:
                    X = np.squeeze(nii_image.get_fdata(), axis=3)
                else: X = nii_image.get_fdata()
                X = ((X / X.max()) * 255).astype(np.uint8)
                X = Image.fromarray(X)
            elif FileType(image_path) == 'npy':
                X = np.load(image_path)
                X = ((X / X.max()) * 255).astype(np.uint8)
                X = Image.fromarray(X)

            X = X.resize((self.args.resize, self.args.resize))
            self.image_list[idx] = X
            self.load_memory[idx] = True
        else:
            X = self.image_list[idx]

        y = torch.tensor(int(self.df['label'][idx]))
        if self.transform:
            X = self.transform(X)

        return X, y

class CustomData_mem2(Dataset):

    def __init__(self, df, images, transform=None):
        self.df = df
        self.images = images
        self.transform = transform

    def __len__(self):
        return len(self.df)
    
    def __getitem__(self, idx):
        X = self.images[idx]
        y = torch.tensor(int(self.df['label'][idx]))

        if self.transform:
            X = self.transform(X)
        return X, y



def get_dataloader(ROOT, args):

    #初始化变量
    
    train_dataset = None
    test_dataset = None

    # 数据预处理
    mean = [0.5, 0.5, 0.5]
    std = [0.5, 0.5, 0.5]
    # mean=[0.485, 0.456, 0.406]
    # std=[0.229, 0.224, 0.225]
    train_transforms = transforms.Compose([
        # transforms.Resize([224,224]),
        # transforms.RandomCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomRotation(10),
        # transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])
    test_transforms = transforms.Compose([
        # transforms.Resize([224,224]),
        transforms.ToTensor(),
        transforms.Normalize(mean=mean, std=std)
    ])

    if args.dataset == "HAM10000":
        from glob import glob
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "HAM10000_metadata.csv"))
        lesion_type = {
            'nv': 'Melanocytic nevi',
            'mel': 'Melanoma',
            'bkl': 'Benign keratosis-like lesions ',
            'bcc': 'Basal cell carcinoma',
            'akiec': 'Actinic keratoses',
            'vasc': 'Vascular lesions',
            'df': 'Dermatofibroma'
        }
        # merging both folders of HAM1000 dataset -- part1 and part2 -- into a single directory
        imageid_path = {os.path.splitext(os.path.basename(x))[0]: x
                        for x in glob(os.path.join(ROOT_PATH, '*', '*.jpg'))}
        # print("path---------------------------------------", imageid_path.get)
        data_df['image_path'] = data_df['image_id'].map(imageid_path.get)
        data_df['cell_type'] = data_df['dx'].map(lesion_type.get)
        data_df['label'] = pd.Categorical(data_df['cell_type']).codes
        train_df, test_df = train_test_split(data_df, test_size=0.2, stratify=data_df['label'])

    elif args.dataset == "Blood":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        test_path = os.path.join(ROOT_PATH, 'images', 'TEST')
        train_path = os.path.join(ROOT_PATH, 'images', 'TRAIN')

        train_dataset = datasets.ImageFolder(root=train_path)
        test_dataset = datasets.ImageFolder(root=test_path)
    
        # 获取训练集和测试集的文件路径及其对应的标签
        train_data = [(file, label) for file, label in train_dataset.samples]
        test_data = [(file, label) for file, label in test_dataset.samples]

        # 创建DataFrame
        train_df = pd.DataFrame(train_data, columns=['image_path', 'label'])
        test_df = pd.DataFrame(test_data, columns=['image_path', 'label'])
        # data_df = pd.concat([train_df, test_df], axis=0)

    elif args.dataset == "COVIDxCXR-4":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        # TODO
    elif args.dataset == "Retinopathy":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "trainLabels.csv"))
        data_df = data_df.rename(columns={'level': 'label'}) 
        data_df['image_path'] = data_df.apply(lambda row: os.path.join(ROOT_PATH, "rescaled_train_896", row['image']+'.png'), axis=1)
        train_df, test_df = train_test_split(data_df, test_size=0.2, stratify=data_df['label'])
    elif args.dataset == "OrganAMNIST":
        ROOT_PATH = os.path.join(ROOT, 'MedMNIST', 'organamnist.npz')
        from MedMNIST import Load_MedMNIST
        return Load_MedMNIST(ROOT_PATH, args)
    elif args.dataset == "OCTMNIST":
        ROOT_PATH = os.path.join(ROOT, 'MedMNIST', 'octmnist.npz')
        # TODO
    elif args.dataset == "TissueMNIST":
        ROOT_PATH = os.path.join(ROOT, 'MedMNIST', 'tissuemnist.npz')
        from MedMNIST import Load_MedMNIST
        return Load_MedMNIST(ROOT_PATH, args)
    elif args.dataset == "PathMNIST":
        ROOT_PATH = os.path.join(ROOT, 'MedMNIST', 'pathmnist.npz')
        # TODO
    elif args.dataset == "NCT-CRC-HE-100K":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        # 获取所有图片路径和对应的标签
        image_paths = []
        labels = []
        class_names = sorted(os.listdir(ROOT_PATH))

        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(ROOT_PATH, class_name)
            for img_name in os.listdir(class_dir):
                image_paths.append(os.path.join(class_dir, img_name))
                labels.append(class_idx)

        data_df = pd.DataFrame({
            'image_path': image_paths,
            'label': labels
        })
        train_df, test_df = train_test_split(data_df, test_size=0.2, stratify=data_df['label'])

    elif args.dataset == "ChestXray":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        mean = [0.5, 0.5, 0.5]
        std = [0.5, 0.5, 0.5]
        data_df = pd.read_csv(os.path.join(ROOT_PATH, 'util', 'Data_Entry_2017.csv'))
        data_df['labelName'] = data_df['Finding Labels'].apply(lambda x: x.split('|')[0])
        data_df['label'] = pd.Categorical(data_df['labelName']).codes
        data_df['image_path'] = data_df['Image Index'].apply(lambda x: os.path.join(ROOT_PATH, 'images', x))

        # exclude_label_codes = [3, 5, 6, 7, 12, 13]
        # labels_to_keep = [3, 5, 6, 7, 12, 13]
        labels_to_keep = [3, 4, 11]
        filtered_df = data_df[data_df['label'].isin(labels_to_keep)].copy()
        label_mapping = {old_label: new_label 
                 for new_label, old_label in enumerate(sorted(labels_to_keep))}
        filtered_df['label'] = filtered_df['label'].map(label_mapping)
        train_df, test_df = train_test_split(filtered_df, test_size=0.2, stratify=filtered_df['label'])

    elif args.dataset == "LIMUC":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        train_path = os.path.join(ROOT_PATH, 'train_and_validation_sets')
        test_path = os.path.join(ROOT_PATH, 'test_set')

        dataset_train = datasets.ImageFolder(root=train_path, transform=train_transforms)
        dataset_test = datasets.ImageFolder(root=test_path, transform=test_transforms)

        # 获取训练集和测试集的文件路径及其对应的标签
        train_data = [(file, label) for file, label in dataset_train.samples]
        test_data = [(file, label) for file, label in dataset_test.samples]

        # 创建DataFrame
        train_df = pd.DataFrame(train_data, columns=['image_path', 'label'])
        test_df = pd.DataFrame(test_data, columns=['image_path', 'label'])

    elif args.dataset == "BRACS":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        train_path = os.path.join(ROOT_PATH, 'BRACS_RoI','latest_version', 'train')
        val_path = os.path.join(ROOT_PATH, 'BRACS_RoI','latest_version', 'val')
        test_path = os.path.join(ROOT_PATH, 'BRACS_RoI', 'latest_version', 'test')
    

        train_dataset = datasets.ImageFolder(root=train_path, transform=train_transforms)
        val_dataset = datasets.ImageFolder(root=val_path, transform=train_transforms)
        test_dataset = datasets.ImageFolder(root=test_path, transform=test_transforms)

        # 获取训练集和测试集的文件路径及其对应的标签
        train_data = [(file, label) for file, label in train_dataset.samples]
        val_data = [(file, label) for file, label in val_dataset.samples]
        test_data = [(file, label) for file, label in test_dataset.samples]

        # 创建DataFrame
        train_df = pd.DataFrame(train_data, columns=['image_path', 'label'])
        val_df = pd.DataFrame(val_data, columns=['image_path', 'label'])
        test_df = pd.DataFrame(test_data, columns=['image_path', 'label'])

        train_df = pd.concat([train_df, val_df], axis=0)

    elif args.dataset == "KneeXray":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_path = os.path.join(ROOT_PATH, 'MedicalExpert-I')
        # 加载训练集
        dataset = datasets.ImageFolder(root=data_path, transform=train_transforms)
        # 获取训练集和测试集的文件路径及其对应的标签
        data = [(file, label) for file, label in dataset.samples]
        # 创建DataFrame
        data_df = pd.DataFrame(data, columns=['image_path', 'label'])
        train_df, test_df = train_test_split(data_df, test_size=0.2, stratify=data_df['label'])

    elif args.dataset == "ADNI":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_path = os.path.join(ROOT_PATH, 'slices')
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "slices.csv"))
        data_df['label'] = pd.Categorical(data_df['Group']).codes
        nii_files = []
        for root, dirs, files in os.walk(data_path):
            for filename in fnmatch.filter(files, '*.nii'):
                nii_files.append(os.path.join(root, filename))
            for filename in fnmatch.filter(files, '*.nii.gz'):
                nii_files.append(os.path.join(root, filename))

        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            # base_name = os.path.splitext(filename)[0]# 去除文件后缀
            last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
            filename = base_name[last_underscore_index + 1:]# 提取下划线后面的内容
            custom_part = filename[:filename.find('.')]
    
            label = data_df['Group'][data_df['ID'] == custom_part].values
            labels.append(label[0])
        # print(nii_files)
        df = pd.DataFrame({'image_path': nii_files, 'label_name': labels})
        df = df[df['label_name'] != 'SMC'] # 移除SMC样本
        df['label_name'] = df['label_name'].apply(lambda x: 'MCI_group' if x in ['MCI', 'LMCI', 'EMCI'] else x)
        # 创建一个映射字典
        label_mapping = {'CN': 0, 'MCI_group': 1, 'AD': 2}
        # 使用映射字典来转换标签列
        df['label'] = df['label_name'].map(label_mapping)
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])
        # print(len(nii_files))

    elif args.dataset == "ABIDE":
        import fnmatch
        # ========= ABIDE-I =========
        # ROOT_PATH = os.path.join(ROOT, args.dataset)
        # data_path = os.path.join(ROOT_PATH, 'ABIDE_T1_preproc')
        # data_df = pd.read_csv(os.path.join(data_path, "Phenotypic_V1_0b.csv"))

        # nii_files = []
        # for root, dirs, files in os.walk(data_path):
        #     for filename in fnmatch.filter(files, '*.nii'):
        #         nii_files.append(os.path.join(root, filename))
        #     for filename in fnmatch.filter(files, '*.nii.gz'):
        #         nii_files.append(os.path.join(root, filename))
        
        # labels = []
        # for file_path in nii_files:
        #     base_name = os.path.basename(file_path) # 获取文件名（带后缀）
        #     # base_name = os.path.splitext(filename)[0]# 去除文件后缀
        #     last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
        #     filename = base_name[last_underscore_index + 1:]# 提取下划线后面的内容
        #     custom_part = filename[:filename.find('.')]
        #     custom_part = custom_part[2:]   # 去除样本ID前两位00
        #     label = data_df['DX_GROUP'][data_df['SUB_ID'] == int(custom_part)].values
        #     labels.append(label[0]-1)
        # df = pd.DataFrame({'image_path': nii_files, 'label': labels})
        # train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])

        # ========= ABIDE-II =========
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_path = os.path.join(ROOT_PATH, 'ABIDE_T2_preproc')
        data_df = pd.read_csv(os.path.join(data_path, "ABIDEII_Composite_Phenotypic.csv"))

        nii_files = []
        for root, dirs, files in os.walk(data_path):
            for filename in fnmatch.filter(files, '*.nii'):
                nii_files.append(os.path.join(root, filename))
            for filename in fnmatch.filter(files, '*.nii.gz'):
                nii_files.append(os.path.join(root, filename))

        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            # base_name = os.path.splitext(filename)[0]# 去除文件后缀
            last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
            filename = base_name[last_underscore_index + 1:]# 提取下划线后面的内容
            custom_part = filename[:filename.find('.')]
            # custom_part = custom_part[2:]   # 去除样本ID前两位00
            label = data_df['DX_GROUP'][data_df['SUB_ID'] == int(custom_part)].values
            labels.append(label[0]-1)
        df = pd.DataFrame({'image_path': nii_files, 'label': labels})
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])
    elif args.dataset == "PPMI":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_path = os.path.join(ROOT_PATH, 'PPMI_slice')
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "info.csv"))
        nii_files = []
        for root, dirs, files in os.walk(data_path):
            for filename in fnmatch.filter(files, '*.npy'):
                nii_files.append(os.path.join(root, filename))


        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            # base_name = os.path.splitext(filename)[0]# 去除文件后缀
            last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
            filename = base_name[last_underscore_index + 1:]# 提取下划线后面的内容
            custom_part = filename[:filename.find('.')]
            # custom_part = custom_part[2:]   # 去除样本ID前两位00
            label = data_df['Group'][data_df['Subject'] == int(custom_part)].values
            labels.append(label[0])

        # print(nii_files)
        df = pd.DataFrame({'image_path': nii_files, 'label_name': labels})
        # df = df[df['label_name'] != 'SMC'] # 移除SMC样本
        df['label_name'] = df['label_name'].apply(lambda x: 'PD' if x in ['Prodromal', 'SWEDD', 'GenCohort Unaff', 'GenReg Unaff', 'GenCohort PD', 'PD'] else x)
        # 创建一个映射字典
        label_mapping = {'Control': 0, 'PD': 1}
        # 使用映射字典来转换标签列
        df['label'] = df['label_name'].map(label_mapping)
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])
        
    elif args.dataset == "ADHD":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        # data_path = os.path.join(ROOT_PATH, 'PPMI_slice')
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "ADHD_phenotypic.csv"))
        nii_files = []
        for root, dirs, files in os.walk(ROOT_PATH):
            for filename in fnmatch.filter(files, '*.nii.gz'):
                nii_files.append(os.path.join(root, filename))

        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            # base_name = os.path.splitext(filename)[0]# 去除文件后缀
            last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
            filename = base_name[last_underscore_index + 1:]# 提取下划线后面的内容
            custom_part = filename[:filename.find('.')]
            # custom_part = custom_part[2:]   # 去除样本ID前两位00
            label = data_df['DX'][data_df['ScanDir ID'] == int(custom_part)].values
            if label[0] > 1: label[0] = 1
            labels.append(label[0])

        df = pd.DataFrame({'image_path': nii_files, 'label': labels})
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])


    elif args.dataset == "OSCC":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        nii_files = []
        for root, dirs, files in os.walk(ROOT_PATH):
            for filename in fnmatch.filter(files, '*.jpg'):
                nii_files.append(os.path.join(root, filename))
        
        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            label =  base_name.split('_')[0]
            labels.append(label)
        df = pd.DataFrame({'image_path': nii_files, 'label_name': labels})
        # 创建一个映射字典
        label_mapping = {'Normal': 0, 'OSCC': 1}
        df['label'] = df['label_name'].map(label_mapping)
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])

    elif args.dataset == "Papilledema":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        # 获取所有图片路径和对应的标签
        image_paths = []
        labels = []
        class_names = sorted(os.listdir(ROOT_PATH))

        for class_idx, class_name in enumerate(class_names):
            class_dir = os.path.join(ROOT_PATH, class_name)
            for img_name in os.listdir(class_dir):
                image_paths.append(os.path.join(class_dir, img_name))
                labels.append(class_idx)

        data_df = pd.DataFrame({
            'image_path': image_paths,
            'label': labels
        })
        train_df, test_df = train_test_split(data_df, test_size=0.2, stratify=data_df['label'])
    
    elif args.dataset == "ODIR":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "ODIR5K.csv"))
        nii_files = []
        for root, dirs, files in os.walk(ROOT_PATH):
            for filename in fnmatch.filter(files, '*.jpg'):
                custom_part = filename[:filename.find('.')]
                parts = custom_part.split("_")
                side = parts[1]
                if side == 'right': continue
                nii_files.append(os.path.join(root, filename))
        
        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            # base_name = os.path.splitext(filename)[0]# 去除文件后缀
            # last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
            # filename = base_name[last_underscore_index + 1:]# 提取下划线后面的内容
            custom_part = base_name[:base_name.find('.')]
            # custom_part = custom_part[2:]   # 去除样本ID前两位00
            # label = data_df['DX'][data_df['ScanDir ID'] == int(custom_part)].values 
            parts = custom_part.split("_")
            sample_id = parts[0]
            side = parts[1]
            row = data_df[data_df["ID"] == int(sample_id)]
            label = np.argmax(row.values[0][3:11] == 1)
            # if side == 'left':
            #     selected_data = row.values[0][3:7]
            #     extended_data = np.concatenate([selected_data, [0, 0, 0, 0]]) 
            #     label = np.argmax(extended_data)
            # elif side == 'right':
            #     selected_data = row.values[0][7:11]
            #     extended_data = np.concatenate([[0, 0, 0, 0], selected_data])
            #     label = np.argmax(extended_data)
            labels.append(label)

        df = pd.DataFrame({'image_path': nii_files, 'label': labels})
        df_filtered = df[df['label'] < 2].copy()
        # df_filtered.loc[df_filtered['label'] > 5, 'label'] -= 1
        train_df, test_df = train_test_split(df_filtered, test_size=0.2, stratify=df_filtered['label'])

    elif args.dataset == "Rufuge":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        # data_df = pd.read_csv(os.path.join(ROOT_PATH, "label.csv"))
        images_dir = os.path.join(ROOT_PATH, 'images')
        csv_path = os.path.join(ROOT_PATH, 'label.csv')
        # 读取CSV文件到DataFrame
        df = pd.read_csv(csv_path, header=0)
                # 为每个图像文件名添加绝对路径
        df['image_path'] = df['ImageName'].apply(lambda x: os.path.join(images_dir, x))

        # 重新排列列的顺序（可选）
        df = df[['image_path', 'label', 'ImageName']]

        # 显示DataFrame的前几行
        print("生成的DataFrame:")
        print(df.head())



        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])

    elif args.dataset == "GBM":
        import fnmatch
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        data_path = os.path.join(ROOT_PATH, 'output_t1_slices_only')
        data_df = pd.read_csv(os.path.join(ROOT_PATH, "labels.csv"))
        nii_files = []
        for root, dirs, files in os.walk(ROOT_PATH):
            for filename in fnmatch.filter(files, '*.png'):
                nii_files.append(os.path.join(root, filename))
        
        labels = []
        for file_path in nii_files:
            base_name = os.path.basename(file_path) # 获取文件名（带后缀）
            # base_name = os.path.splitext(filename)[0]# 去除文件后缀
            last_underscore_index = base_name.rfind('_')# 查找最后一个下划线的位置
            filename = base_name[0:last_underscore_index]# 提取下划线后面的内容
            # custom_part = filename[:filename.find('.')]
            # custom_part = custom_part[2:]   # 去除样本ID前两位00
            label = data_df['grade'][data_df['case_id'] == filename].values
            # if label[0] > 1: label[0] = 1
            labels.append(label[0])
        df = pd.DataFrame({'image_path': nii_files, 'label': labels})
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])
    
    elif args.dataset == "Arthrosis":
        image_paths = []
        labels = []
        class_names = []
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        # 先获取所有类别名称，并按字母顺序排序（确保数字标签一致）
        class_names = sorted([d for d in os.listdir(ROOT_PATH) 
                            if os.path.isdir(os.path.join(ROOT_PATH, d))])
        class_to_idx = {class_name: idx for idx, class_name in enumerate(class_names)}
        print(class_names)
        print(class_to_idx)

        # 遍历每个类别文件夹
        for class_name in class_names:
            class_path = os.path.join(ROOT_PATH, class_name)
            
            # 遍历类别文件夹下的所有子文件夹和文件
            for root, _, files in os.walk(class_path):
                for file in files:
                    # 检查文件是否是图片(可根据需要扩展)
                    if file.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp', '.gif', '.webp')):
                        full_path = os.path.abspath(os.path.join(root, file))
                        image_paths.append(full_path)
                        labels.append(class_to_idx[class_name])  # 使用数字标签
        
        df = pd.DataFrame({'image_path': image_paths, 'label': labels})
        # labels_to_keep = [0, 2, 4, 5]
        # filtered_df = df[df['label'].isin(labels_to_keep)].copy()
        # label_mapping = {old_label: new_label 
        #          for new_label, old_label in enumerate(sorted(labels_to_keep))}
        # filtered_df['label'] = filtered_df['label'].map(label_mapping)

        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])

    elif args.dataset == "ASDFace":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        def load_and_convert_to_abs(txt_path, base_dir):
            data = []
            with open(txt_path, 'r') as f:
                for line in f:
                    # 分割每行的路径和标签
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        rel_path = parts[0]
                        label = parts[1]
                        # 转换为绝对路径
                        abs_path = os.path.abspath(os.path.join(base_dir, rel_path))
                        data.append({'image_path': abs_path, 'label': label})
            return pd.DataFrame(data)

        # 设置你的基础目录路径(包含train和val文件夹的目录)
        # base_directory = '.'  # 修改为你的实际路径

        # 假设txt文件在train和val文件夹内
        train_txt = os.path.join(ROOT_PATH, 'train.txt')
        val_txt = os.path.join(ROOT_PATH, 'val.txt')
        # 加载并转换数据
        train_df = load_and_convert_to_abs(train_txt, ROOT_PATH)
        val_df = load_and_convert_to_abs(val_txt, ROOT_PATH)
        # 合并两个DataFrame
        combined_df = pd.concat([train_df, val_df], ignore_index=True)
        # 显示结果
        # print(combined_df.head())
        train_df, test_df = train_test_split(combined_df, test_size=0.2, stratify=combined_df['label'])

    elif args.dataset == "ABIDEfMRI":
        from pathlib import Path
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        npy_files = list(Path(os.path.join(ROOT, args.dataset, 'images')).glob('*.npy'))
        df_csv = pd.read_csv(os.path.join(ROOT_PATH, "Phenotypic_V1_0b_preprocessed1.csv"))
        
        results = []
        
        for npy_file in npy_files:
            file_id = npy_file.stem
            
            # 使用指定的列名进行匹配
            matching_rows = df_csv[df_csv['subject'] == int(file_id)]
            
            label = matching_rows.iloc[0]["DX_GROUP"]-1
            results.append({
                'image_path': str(npy_file.absolute()),
                'label': label
            })

        df = pd.DataFrame(results)
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])

    elif args.dataset == "ISIC2020":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        df = pd.read_csv(os.path.join(ROOT_PATH, "ISIC_2020_Training_GroundTruth.csv"))
        df['image_path'] = df['image_name'].apply(lambda x: os.path.join(ROOT_PATH, "train", f"{x}.jpg"))
        # 或者如果你想要直接使用两列
        result_df = df[['image_path', 'target']].copy()
        result_df.columns = ['image_path', 'label']  # 重命名列
        train_df, test_df = train_test_split(result_df, test_size=0.2, stratify=result_df['label'])
    
    elif args.dataset == "PADUFES":
        ROOT_PATH = os.path.join(ROOT, args.dataset)
        df = pd.read_csv(os.path.join(ROOT_PATH, "metadata.csv"))
        df['image_path'] = df['img_id'].apply(lambda x: os.path.join(ROOT_PATH, "images", x))
        df['label'] = pd.Categorical(df['diagnostic']).codes
        # 或者如果你想要直接使用两列
        # result_df = df[['image_path', 'target']].copy()
        # result_df.columns = ['image_path', 'label']  # 重命名列
        train_df, test_df = train_test_split(df, test_size=0.2, stratify=df['label'])


    # 统计数据集信息
    other = {}
    train_df = train_df.reset_index()
    test_df = test_df.reset_index()
    # 查看训练集和测试集每个类别的数量
    train_label_counts = train_df['label'].value_counts()
    test_label_counts = test_df['label'].value_counts()
    label_counts = train_label_counts.add(test_label_counts, fill_value=0)
    GIR = calc_GIR(label_counts)
    other['num_class'] = len(label_counts)
    print("label counts:")
    print(label_counts)
    print(f"多分类不平衡比-GIR: {GIR}")

    # 创建训练集和测试集的Dataset
    if args.load == "disk":
        # 创建训练集和测试集的Dataset
        train_dataset = CustomData_disk(train_df, transform=train_transforms, args=args)
        test_dataset = CustomData_disk(test_df, transform=test_transforms, args=args)
    
    elif args.load == "mem1":
        # 创建训练集和测试集的Dataset
        train_dataset = CustomData_mem1(train_df, transform=train_transforms, args=args)
        test_dataset = CustomData_mem1(test_df, transform=test_transforms, args=args)
    elif args.load == "mem2": #适用于自然2D图像
        tqdm.pandas()
        train_images = []
        test_images = []
        for subject_path in tqdm(train_df['image_path'], total=len(train_df['image_path'])):
            X = Image.open(subject_path).convert('RGB')
            X = X.resize((args.resize, args.resize))
            train_images.append(X)

        for subject_path in tqdm(test_df['image_path'], total=len(test_df['image_path'])):
            X = Image.open(subject_path).convert('RGB')
            X = X.resize((args.resize, args.resize))
            test_images.append(X)

        # 创建训练集和测试集的Dataset
        train_dataset = CustomData_mem2(train_df, train_images, transform=train_transforms)
        test_dataset = CustomData_mem2(test_df, test_images, transform=test_transforms)

    # 客户端数据划分
    # 非独立同分布划分
    if args.noiid == True:
        train_client_index = dirichlet_distribution_split(train_df, other['num_class'], args.num_client, alpha=args.alpha, seed=args.seed)
        print_client_data_statistics(train_df, train_client_index, other['num_class'])

    else:
        # 独立同分布
        train_client_index = dataset_iid(train_dataset, args.num_client)

    # 测试集一样
    test_client_index = dataset_iid(test_dataset, args.num_client)

    return train_dataset, test_dataset, train_client_index, test_client_index, other

def print_client_data_statistics(df, client_data_indices, num_classes):
    """
    打印每个客户端的样本数量，以及每个类别的数量。
    
    参数:
    df (pd.DataFrame): 数据集的DataFrame, 包含 'image_path' 和 'label' 列。
    client_data_indices (list of lists): 每个子列表包含分配给每个客户端的样本索引。
    num_classes (int): 数据集中类别的数量。
    """
    for client_id, indices in enumerate(client_data_indices):
        client_df = df.iloc[indices]
        total_samples = len(client_df)
        class_counts = client_df['label'].value_counts().reindex(range(num_classes), fill_value=0)
        
        print(f"Client {client_id}:")
        print(f"  Total samples: {total_samples}")
        print("  Class counts:")
        for class_id, count in class_counts.items():
            print(f"    Class {class_id}: {count}")
        print()

if __name__ == "__main__":
    pass
