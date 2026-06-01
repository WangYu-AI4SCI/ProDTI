
import torch
import torch.nn as nn
import torch.nn.functional as F

class CELoss(nn.Module):
    def __init__(self, weight_CE=None, DEVICE="cuda", neg_soft=0.1):
        super(CELoss, self).__init__()
        self.DEVICE = DEVICE
        self.neg_soft = float(neg_soft)
        self.log_softmax = nn.LogSoftmax(dim=1)
    def forward(self, predicted, labels):
        predicted = predicted.to(self.DEVICE)
        labels = labels.to(self.DEVICE).float()

        log_prob = self.log_softmax(predicted)
        target = torch.zeros_like(log_prob)


        mask_pos = (labels >= 0.999)
        target[mask_pos, 1] = 1.0
        mask_soft = ~mask_pos
        if mask_soft.any():
            r = labels[mask_soft].clamp(0.0, 1.0)
            target[mask_soft, 0] = r
            target[mask_soft, 1] = 1.0 - r

        loss = -(target * log_prob).sum(dim=1).mean()
        return loss


class NNPULoss(nn.Module):
    def __init__(self, prior, DEVICE,
                 gamma=0.5, beta=0.02, reliable_threshold=0.95,
                 std_weight=1.0):
        super().__init__()
        self.pi_p = float(prior)
        self.gamma_nnpu = float(gamma)
        self.beta = float(beta)
        self.reliable_threshold = float(reliable_threshold)
        self.alpha = 0.4
        self.beta_weight = 0.2
        self.gamma_weight = 0.3
        self.std_weight = float(std_weight)
        self.std_beta = 0.1
        self.DEVICE = DEVICE
        self.sigmoid = torch.sigmoid
    def forward(self, predicted, labels):
        predicted = predicted.to(self.DEVICE)
        labels = labels.to(self.DEVICE).float()
        g = predicted[:, 1] - predicted[:, 0]
        mask_p = (labels >= 0.9999)
        mask_rn = (labels < 0.9999) & (labels >= self.reliable_threshold)
        mask_u = (labels < self.reliable_threshold)
        if mask_p.sum() == 0 or mask_u.sum() == 0:
            base_loss = torch.zeros((), device=self.DEVICE)
        else:
            g_p = g[mask_p]
            g_rn = g[mask_rn] if mask_rn.sum() > 0 else None
            g_u = g[mask_u]
            pos_risk = self.alpha * self.pi_p * torch.mean(self.sigmoid(-g_p))
            reliable_neg_risk = 0.0
            if mask_rn.sum() > 0 and g_rn is not None:
                reliable_neg_risk = self.beta_weight * torch.mean(self.sigmoid(g_rn))
            R_p = torch.mean(self.sigmoid(g_p))
            u_scores = labels[mask_u]
            u_weights = (u_scores / self.reliable_threshold).clamp(min=1e-6)
            u_weights = u_weights
            u_weights = u_weights / u_weights.mean().detach()
            R_u_prime = torch.mean(u_weights * self.sigmoid(g_u))
            neg_risk = R_u_prime - self.pi_p * R_p
            if neg_risk < -self.beta:
                unbiased_correction = -self.gamma_nnpu * neg_risk
            else:
                unbiased_correction = torch.clamp(neg_risk, min=0.0)
            unbiased_correction_weighted = self.gamma_weight * unbiased_correction
            base_loss = pos_risk + reliable_neg_risk + unbiased_correction_weighted
            base_loss = torch.clamp(base_loss, min=0.0)
        std_loss = torch.zeros((), device=self.DEVICE)
        if self.std_weight > 0 and mask_p.sum() > 0:
            mask_u_std = ~mask_p
            if mask_u_std.sum() > 0:
                g_p_std = g[mask_p]
                g_u_std = g[mask_u_std]
                loss_pos_p = torch.sigmoid(-g_p_std).mean()
                loss_neg_p = torch.sigmoid(g_p_std).mean()
                loss_neg_u = torch.sigmoid(g_u_std).mean()
                neg_risk_std = loss_neg_u - self.pi_p * loss_neg_p
                neg_risk_std = torch.clamp(neg_risk_std, min=-self.std_beta)
                std_loss = self.pi_p * loss_pos_p + torch.clamp(neg_risk_std, min=0.0)
        total_loss = base_loss + self.std_weight * std_loss
        return total_loss




