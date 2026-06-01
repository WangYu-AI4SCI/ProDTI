import torch
import numpy as np
import torch.nn.functional as F
from tqdm import tqdm
from prefetch_generator import BackgroundGenerator
from sklearn.metrics import (accuracy_score, auc, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score,
                             confusion_matrix, f1_score)


def test_precess(MODEL, pbar, LOSS, DEVICE, FOLD_NUM):
    if isinstance(MODEL, list):
        for item in MODEL:
            item.eval()
    else:
        MODEL.eval()
    test_losses = []
    Y, P, S = [], [], []
    with torch.no_grad():
        for i, data in pbar:
            '''data preparation '''
            compounds, proteins, labels = data
            compounds = compounds.to(DEVICE)
            proteins = proteins.to(DEVICE)
            labels = labels.to(DEVICE)

            if isinstance(MODEL, list):
                predicted_scores = torch.zeros(2).to(DEVICE)
                for i in range(len(MODEL)):
                    predicted_scores = predicted_scores + \
                        MODEL[i](compounds, proteins)
                predicted_scores = predicted_scores / FOLD_NUM
            else:
                predicted_scores = MODEL(compounds, proteins)
            loss = LOSS(predicted_scores, labels)
            correct_labels = labels.to('cpu').data.numpy()
            predicted_scores = F.softmax(
                predicted_scores, 1).to('cpu').data.numpy()
            predicted_labels = np.argmax(predicted_scores, axis=1)
            predicted_scores = predicted_scores[:, 1]

            Y.extend(correct_labels)
            P.extend(predicted_labels)
            S.extend(predicted_scores)
            test_losses.append(loss.item())
    Precision = precision_score(Y, P)
    Recall = recall_score(Y, P)
    AUC = roc_auc_score(Y, S)
    precision, recall, _ = precision_recall_curve(Y, S)
    PRC = auc(recall, precision)
    Accuracy = accuracy_score(Y, P)
    F1 = f1_score(Y, P)
    idx = np.argsort(S)[::-1]
    top10 = idx[:100]
    p_at_10 = np.sum(np.array(Y)[top10] == 1) / 100
    test_loss = np.average(test_losses)
    cm = confusion_matrix(Y, P, labels=[0, 1])
    acc_0 = cm[0, 0] / cm[0, :].sum() if cm[0, :].sum() > 0 else 0.0
    acc_1 = cm[1, 1] / cm[1, :].sum() if cm[1, :].sum() > 0 else 0.0

    print(f"Class 0 accuracy (recall for label 0): {acc_0:.4f}")
    print(f"Class 1 accuracy (recall for label 1): {acc_1:.4f}")
    return Y, P, S, test_loss, Accuracy, AUC, PRC, F1, p_at_10, Precision, Recall

def test_model(MODEL, dataset_loader, save_path, DATASET, LOSS, DEVICE, dataset_class="Train", save=True, FOLD_NUM=1):
    from tqdm import tqdm
    from prefetch_generator import BackgroundGenerator

    test_pbar = tqdm(
        enumerate(BackgroundGenerator(dataset_loader)),
        total=len(dataset_loader))
    T, P, S, loss_test, Accuracy_test, AUC_test, PRC_test, F1_test, P10_test, Precision_test, Recall_test = test_precess(
        MODEL, test_pbar, LOSS, DEVICE, FOLD_NUM)

    if save:
        if FOLD_NUM == 1:
            filepath = save_path + "/{}_{}_prediction.txt".format(DATASET, dataset_class)
        else:
            filepath = save_path + "/{}_{}_ensemble_prediction.txt".format(DATASET, dataset_class)
        with open(filepath, 'a') as f:
            for i in range(len(T)):
                f.write(str(T[i]) + " " + str(P[i]) + '\n')

    results = '{}: Loss:{:.5f};ACC:{:.5f};F1:{:.5f};AUC:{:.5f};AUPR:{:.5f};P@10:{:.5f};Precision:{:.5f};Recall:{:.5f}.'.format(
        dataset_class, loss_test, Accuracy_test, F1_test, AUC_test, PRC_test, P10_test, Precision_test, Recall_test
    )

    print(results)
    return results, Accuracy_test, AUC_test, PRC_test, F1_test, P10_test, T, S, Precision_test, Recall_test

