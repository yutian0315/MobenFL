import torch
import torchvision.models as models
import torch.nn as nn
import torch.nn.functional as F

class ResNet18(nn.Module):
    def __init__(self, num_classes):
        super(ResNet18, self).__init__()
        input_channel = 3
        # 加载预训练的ResNet-18模型，并去掉最后一层全连接层
        # IMAGENET1K_V1
        # resnet18 = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        # resnet18 = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
        resnet18 = models.resnet18(weights=None)

        if input_channel == 1:
            # 保存原始的卷积层权重
            original_weights = resnet18.conv1.weight.data
            # 修改第一层卷积层的输入通道数
            resnet18.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            # 初始化新的卷积层权重
            with torch.no_grad():
                # 平均化原始权重的三个通道并复制到新的卷积层
                resnet18.conv1.weight.data = original_weights.mean(dim=1, keepdim=True)

        self._features = nn.Sequential(*list(resnet18.children())[:-1])
        # 添加一个新的全连接层，将输出特征映射到类别数
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self._features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out = self._features(x)
        out = F.avg_pool2d(out, out.shape[2])
        feat = out.view(out.size(0), -1)
        return feat

class ResNet34(nn.Module):
    def __init__(self, num_classes):
        super(ResNet34, self).__init__()
        # 加载预训练的ResNet-18模型，并去掉最后一层全连接层
        # IMAGENET1K_V1
        # resnet18 = models.resnet34(weights=models.ResNet34_Weights.DEFAULT)
        # resnet18 = models.resnet34(weights=models.ResNet34_Weights.IMAGENET1K_V1)
        resnet34 = models.resnet34(weights=None)
        self._features = nn.Sequential(*list(resnet34.children())[:-1])
        # 添加一个新的全连接层，将输出特征映射到类别数
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        x = self._features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out = self._features(x)
        out = F.avg_pool2d(out, out.shape[2])
        feat = out.view(out.size(0), -1)
        return feat

class ResNet50(nn.Module):
    def __init__(self, num_classes):
        super(ResNet50, self).__init__()
        # 加载预训练的ResNet-18模型，并去掉最后一层全连接层
        # IMAGENET1K_V1
        # resnet18 = models.ResNet50(weights=models.ResNet50_Weights.DEFAULT)
        # resnet18 = models.ResNet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        resnet50 = models.resnet50(weights=None)

        self._features = nn.Sequential(*list(resnet50.children())[:-1])
        # 添加一个新的全连接层，将输出特征映射到类别数
        self.fc = nn.Linear(2048, num_classes)

    def forward(self, x):
        x = self._features(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x

    def features(self, x: torch.Tensor) -> torch.Tensor:
        out = self._features(x)
        out = F.avg_pool2d(out, out.shape[2])
        feat = out.view(out.size(0), -1)
        return feat


class LocalModel(nn.Module):
    def __init__(self, feature_extractor, head):
        super(LocalModel, self).__init__()

        self.feature_extractor = feature_extractor
        self.head = head

    def forward(self, x, feat=False):
        out = self.feature_extractor(x)
        if feat:
            return out
        else:
            out = self.head(out)
            return out

if __name__ == "__main__":
    resnet18 = models.resnet18(weights=None)
    print(resnet18)