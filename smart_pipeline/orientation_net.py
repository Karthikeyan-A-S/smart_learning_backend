import torch
from torch import nn
from torchvision.models import mobilenet_v3_large

class OrientationNet(nn.Module):
    def __init__(self, schema, weights=None):
        super().__init__()
        base = mobilenet_v3_large(weights=None)
        if weights is not None:
            base.load_state_dict(torch.load(weights, map_location='cpu', weights_only=True))
        self.encoder = base.features
        self.embedding = nn.Embedding(29,32)
        self.spatial = nn.Sequential(nn.Conv2d(960,64,1), nn.GroupNorm(8,64),
                                     nn.SiLU(), nn.AdaptiveAvgPool2d(4), nn.Flatten())
        self.head = nn.Sequential(nn.Linear(2016,512), nn.LayerNorm(512), nn.SiLU(),
                                  nn.Dropout(.22), nn.Linear(512,8))
        counts = torch.tensor([len(schema['states_by_class_id'][str(i)]) for i in range(29)])
        self.register_buffer('valid', torch.arange(8)[None,:] < counts[:,None])
        self.register_buffer('mean',torch.tensor([.485,.456,.406]).view(1,3,1,1))
        self.register_buffer('std',torch.tensor([.229,.224,.225]).view(1,3,1,1))

    def forward(self, image, class_id):
        x = self.encoder((image-self.mean)/self.std)
        features = torch.cat([x.mean((2,3)),self.spatial(x),self.embedding(class_id)],dim=1)
        return self.head(features).float().masked_fill(~self.valid[class_id],-torch.inf)

    def stage(self, epoch):
        self.train()
        start = len(self.encoder) if epoch<=3 else 13 if epoch<=8 else 8 if epoch<=15 else 0
        for i,block in enumerate(self.encoder):
            block.requires_grad_(i>=start)
            block.train(i>=start)
        return start
