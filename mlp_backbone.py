import torch
import torch.nn as nn

torch.manual_seed(0)

class MLPBackbone(nn.Module):
    def __init__(self, in_dim, hidden_dims):
        super().__init__()
        layers = []
        for h in hidden_dims:
            layers.append(nn.Linear(in_dim, h))
            layers.append(nn.ELU())
            in_dim = h
        self.net = nn.Sequential(*layers)
        self.out_dim = in_dim
    
    def forward(self, x):
        return self.net(x)

class Policy(nn.Module):
    def __init__(self, obs_dim=96, body_dim=29, hand_dim=7):
        super().__init__()
        self.backbone = MLPBackbone(obs_dim, [256, 128, 64])
        self.body_head = nn.Linear(self.backbone.out_dim, body_dim)
        self.hand_head = nn.Linear(self.backbone.out_dim, hand_dim)

    def forward(self, obs):
        feat = self.backbone(obs)
        return self.body_head(feat), self.hand_head(feat)

if __name__ == "__main__":
    
    obs = torch.randn(4096, 96)         # poop data
    body_target = torch.tanh(obs @ torch.randn(96, 29))
    hand_target = torch.tanh(obs @ torch.randn(96, 7) * 0.1)

        # train instant model 
    policy = Policy()
    optimizer = torch.optim.Adam(policy.parameters(), lr=1e-3)

    for step in range(501):
        idx = torch.randint(0, len(obs), (256, 1))
        body, hand = policy(obs[idx])
        loss = ((body - body_target[idx]) ** 2).mean() + ((hand - hand_target[idx]) ** 2).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if step % 100 == 0:
            print(step, round(loss.item(), 4))
        
    feat = policy.backbone(obs[:1])
    body, hand= policy(obs[:1])
    print(feat.shape, body.shape, hand.shape)

    ## leaning hand

    for p in policy.backbone.parameters():
        p.requires_grad = False # 백본 고정
    
    policy.hand_head == nn.Linear(policy.backbone.out_dim, 7)
    optimizer = torch.optim.Adam(policy.hand_head.parameters(), lr=1e-3)