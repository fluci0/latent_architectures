import copy
import torch
from torch import nn

class VisualEncoder(nn.Module):
    def __init__(self, embed_dim = 64, pool_size = 1):
        super().__init__()
        layers = []
        in_ch = 3 #for RGB
        kernel = 3
        #CNN
        for out_ch in (16, 32, 64, 64):
            layers += [nn.Conv2d(in_ch, 
                                 out_ch, 
                                 kernel, 
                                 stride = 2, 
                                 padding = 1), 
                       nn.ReLU(inplace = True)]
            in_ch = out_ch
            
        # Spatial pooling
        pooled_features = 64 * pool_size ** 2

        self.net = nn.Sequential(*layers,
                                 nn.AdaptiveAvgPool2d(pool_size), 
                                 nn.Flatten(), 
                                 nn.Linear(pooled_features, embed_dim))
        
    def forward(self, x): 
        return self.net(x)

class TemporalEncoder(nn.Module):
    def __init__(self, frames = 8, embed_dim = 64, latent_dim = 16, pool_size = 1):
        super().__init__()
        self.visual = VisualEncoder(embed_dim, pool_size)
        self.temporal = nn.Sequential(nn.Linear(frames * embed_dim, 256),
                                      nn.ReLU(),
                                      nn.Linear(256, 128), 
                                      nn.ReLU(), 
                                      nn.Linear(128, latent_dim))
    def forward(self,x):
        b, t, c, h, w = x.shape
        h = self.visual(x.reshape(b * t, c, h, w)).reshape(b, t, -1)
        return self.temporal(h.flatten(1))

#Predictor - MLP
class TemporalJEPA(nn.Module):
    def __init__(self, frames = 8, embed_dim = 64, latent_dim = 16, pool_size = 1):
        super().__init__()
        self.context = TemporalEncoder(frames, embed_dim, latent_dim, pool_size)
        self.target = copy.deepcopy(self.context)
        self.predictor = nn.Sequential(nn.Linear(latent_dim, 128), 
                                       nn.ReLU(),
                                       nn.Linear(128, 128), 
                                       nn.ReLU(),
                                       nn.Linear(128, latent_dim))
        self.target.requires_grad_(False) #Deactivating gradient, to allow using EMA
    @torch.no_grad()
    def update_target(self,m):
        # p_t: Parameters of target
        # p_c: Parameters of context
        for p_t, p_c in zip(self.target.parameters(), self.context.parameters()):
            p_t.lerp_(p_c, 1 - m) #lerp_: linear interpolation
    def forward(self, context, future):
        pred = self.predictor(self.context(context))
        with torch.no_grad(): 
            target = self.target(future)
        return pred, target
