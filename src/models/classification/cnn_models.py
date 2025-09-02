import torch.nn as nn
import timm

class CropClassifier(nn.Module):
    def __init__(self, model_name='resnet18', num_classes=18, pretrained=True):
        super().__init__()
        # Use timm to support many backbones
        backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        in_features = backbone.num_features
        self.backbone = backbone
        self.classifier = nn.Linear(in_features, num_classes)
        self.model_name = model_name

    def forward(self, x):
        feats = self.backbone(x)
        return self.classifier(feats)
