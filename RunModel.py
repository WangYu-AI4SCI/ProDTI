
import os
import random
import pickle

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from prefetch_generator import BackgroundGenerator
from sklearn.metrics import (accuracy_score, auc, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from torch.utils.data import DataLoader
from tqdm import tqdm
from config import hyperparameter
from model import PRODTI
from utils.DataPrepare import shuffle_dataset
from utils.DataSetsFunction import CustomDataSet, collate_fn
from utils.EarlyStoping import EarlyStopping
from LossFunction import CELoss,NNPULoss
from utils.TestModel import test_model
from utils.ShowResult import show_result
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
all_Y, all_S = [], []
def _cycle_iter(dataloader):
    while True:
        for batch in dataloader:
            yield batch
def run_model(SEED, DATASET, MODEL, K_Fold, LOSS):
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    hp = hyperparameter()
    assert DATASET in ["DrugBank", "GPCRs", "ion_channel", "BioSNAP"]
    print("Train in " + DATASET)
    print("load data")
    train_softce_path = "soft"
    train_nnpu_path   = "nnpu"
    valid_path = "val"
    test_path  = "test"
    with open(train_softce_path, "r") as f:
        train_softce_list = f.read().strip().split('\n')
    with open(train_nnpu_path, "r") as f:
        train_nnpu_list = f.read().strip().split('\n')
    with open(valid_path, "r") as f:
        valid_data_list = f.read().strip().split('\n')
    with open(test_path, "r") as f:
        test_data_list = f.read().strip().split('\n')

    print('Number of Train softce set: {}'.format(len(train_softce_list)))
    print('Number of Train nnpu   set: {}'.format(len(train_nnpu_list)))
    print('Number of Valid set: {}'.format(len(valid_data_list)))
    print('Number of Test  set: {}'.format(len(test_data_list)))
    Accuracy_List_stable, AUC_List_stable, AUPR_List_stable = [], [], []
    F1_List_stable, P10_List_stable = [], []
    Precision_List_stable, Recall_List_stable = [], []

    print('*' * 25, 'Single Split Dual-Track (hard paths)', '*' * 25)

    train_softce_dataset = CustomDataSet(train_softce_list)
    train_nnpu_dataset   = CustomDataSet(train_nnpu_list)
    valid_dataset = CustomDataSet(valid_data_list)
    test_dataset  = CustomDataSet(test_data_list)
    train_softce_loader = DataLoader(
        train_softce_dataset,
        batch_size=hp.Batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=True
    )
    train_nnpu_loader = DataLoader(
        train_nnpu_dataset,
        batch_size=hp.Batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=True
    )
    valid_loader = DataLoader(
        valid_dataset,
        batch_size=hp.Batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=False
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=hp.Batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
        drop_last=False
    )
    model = MODEL(hp).to(DEVICE)
    weight_p, bias_p = [], []
    for p in model.parameters():
        if p.dim() > 1:
            nn.init.xavier_uniform_(p)
    for name, p in model.named_parameters():
        if 'bias' in name:
            bias_p += [p]
        else:
            weight_p += [p]

    optimizer = optim.AdamW(
        [{'params': weight_p, 'weight_decay': hp.weight_decay},
         {'params': bias_p, 'weight_decay': 0}],
        lr=hp.Learning_rate
    )

    train_size = len(train_softce_dataset) + len(train_nnpu_dataset)
    scheduler = optim.lr_scheduler.CyclicLR(
        optimizer,
        base_lr=hp.Learning_rate,
        max_lr=hp.Learning_rate * 10,
        cycle_momentum=False,
        step_size_up=max(1, train_size // hp.Batch_size)
    )

    warmup_epochs = 0
    gamma_max = 1
    gamma_min = 0.8

    def compute_gamma(epoch: int) -> float:
        if epoch <= warmup_epochs:
            return float(gamma_max)

        mid_epoch = max(warmup_epochs + 1, hp.Epoch // 2)
        T = max(1, mid_epoch - warmup_epochs)
        t = min(max(0, epoch - warmup_epochs), T)

        cosine = 0.5 * (1.0 + np.cos(np.pi * (t / T)))
        g = gamma_min + (gamma_max - gamma_min) * cosine
        return float(g)

    Loss_CE = CELoss(DEVICE=DEVICE)

    pi_p = 0.1
    Loss_nnPU = NNPULoss(prior=pi_p, DEVICE=DEVICE, reliable_threshold=0.90)
    Loss_eval = Loss_CE

    save_path = "./" + DATASET + "/random_split"
    os.makedirs(save_path, exist_ok=True)
    file_results = os.path.join(save_path, 'The_results_of_whole_dataset.txt')

    early_stopping = EarlyStopping(
        savepath=save_path,
        patience=hp.Patience,
        verbose=True,
        delta=0
    )
    it_ce = _cycle_iter(train_softce_loader)
    it_pu = _cycle_iter(train_nnpu_loader)
    steps_per_epoch = max(len(train_softce_loader), len(train_nnpu_loader))
    for epoch in range(1, hp.Epoch + 1):
        if early_stopping.early_stop:
            break
        gamma_now = compute_gamma(epoch)
        model.train()
        if hasattr(Loss_nnPU, "reset_epoch_stats"):
            Loss_nnPU.reset_epoch_stats()
        ce_losses, pu_losses = [], []

        pbar = tqdm(range(steps_per_epoch), desc=f"Epoch {epoch} [Train]")
        for _ in pbar:
            batch_ce = next(it_ce)
            batch_pu = next(it_pu)
            ce_comp, ce_prot, ce_y = batch_ce
            pu_comp, pu_prot, pu_y = batch_pu
            ce_comp = ce_comp.to(DEVICE); ce_prot = ce_prot.to(DEVICE); ce_y = ce_y.to(DEVICE)
            pu_comp = pu_comp.to(DEVICE); pu_prot = pu_prot.to(DEVICE); pu_y = pu_y.to(DEVICE)
            optimizer.zero_grad()
            logits_ce = model(ce_comp, ce_prot)
            loss_ce = Loss_CE(logits_ce, ce_y)
            (gamma_now * loss_ce).backward()
            ce_losses.append(loss_ce.item())
            if gamma_now < 1.0:
                logits_pu = model(pu_comp, pu_prot)
                loss_pu = Loss_nnPU(logits_pu, pu_y)
                ((1.0 - gamma_now) * loss_pu).backward()
                pu_losses.append(loss_pu.item())
            optimizer.step()
            scheduler.step()

        ce_epoch = float(np.mean(ce_losses)) if ce_losses else 0.0
        pu_epoch = float(np.mean(pu_losses)) if pu_losses else 0.0
        train_total_epoch = gamma_now * ce_epoch + (1.0 - gamma_now) * pu_epoch
        valid_losses = []
        model.eval()
        Y, P, S = [], [], []
        with torch.no_grad():
            for valid_data in BackgroundGenerator(valid_loader):
                v_comp, v_prot, v_y = valid_data
                v_comp = v_comp.to(DEVICE)
                v_prot = v_prot.to(DEVICE)
                v_y = v_y.to(DEVICE)

                v_logits = model(v_comp, v_prot)
                v_loss = Loss_eval(v_logits, v_y)
                valid_losses.append(v_loss.item())

                v_y_np = v_y.to('cpu').data.numpy()
                v_prob = F.softmax(v_logits, 1).to('cpu').data.numpy()
                v_pred = np.argmax(v_prob, axis=1)
                v_score = v_prob[:, 1]

                Y.extend(v_y_np)
                P.extend(v_pred)
                S.extend(v_score)

        Precision_dev = precision_score(Y, P)
        Recall_dev = recall_score(Y, P)
        Accuracy_dev = accuracy_score(Y, P)
        AUC_dev = roc_auc_score(Y, S)
        precision, recall, _ = precision_recall_curve(Y, S)
        PRC_dev = auc(recall, precision)
        valid_epoch = float(np.mean(valid_losses)) if valid_losses else 0.0
        epoch_len = len(str(hp.Epoch))
        print_msg = (f'[{epoch:>{epoch_len}}/{hp.Epoch:>{epoch_len}}] '
                     f'train_total: {train_total_epoch:.5f} '
                     f'gamma: {gamma_now:.2f} '
                     f'valid_loss: {valid_epoch:.5f} '
                     f'valid_AUC: {AUC_dev:.5f} '
                     f'valid_PRC: {PRC_dev:.5f} '
                     f'valid_Accuracy: {Accuracy_dev:.5f} '
                     f'valid_Precision: {Precision_dev:.5f} '
                     f'valid_Recall: {Recall_dev:.5f}')
        print(print_msg)

        early_stopping(PRC_dev, model, epoch)

    model.load_state_dict(torch.load(
        os.path.join(early_stopping.savepath, 'valid_best_checkpoint.pth')
    ))
    validset_results, _, _, _, _, _, _, _, _, _ = test_model(
        model, valid_loader, save_path, DATASET, Loss_eval, DEVICE,
        dataset_class="Valid", FOLD_NUM=1
    )
    (testset_results,
     Accuracy_test, AUC_test, AUPR_test,
     F1_test, P10_test, Y_test, S_test,
     Precision_test, Recall_test) = test_model(
        model, test_loader, save_path, DATASET, Loss_eval, DEVICE,
        dataset_class="Test", FOLD_NUM=1
    )

    all_Y.extend(Y_test)
    all_S.extend(S_test)

    Accuracy_List_stable.append(Accuracy_test)
    AUC_List_stable.append(AUC_test)
    AUPR_List_stable.append(AUPR_test)
    F1_List_stable.append(F1_test)
    P10_List_stable.append(P10_test)
    Precision_List_stable.append(Precision_test)
    Recall_List_stable.append(Recall_test)

    with open(file_results, 'a') as f:
        f.write("Test the stable model (Dual-Track, combined gradients)\n")
        f.write(validset_results + '\n')
        f.write(testset_results + '\n')

    show_result(
        DATASET,
        Accuracy_List_stable,
        AUC_List_stable,
        AUPR_List_stable,
        F1_List_stable,
        P10_List_stable,
        Precision_List_stable,
        Recall_List_stable,
        Ensemble=False
    )


