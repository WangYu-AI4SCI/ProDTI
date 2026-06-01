
import numpy as np

def show_result(DATASET,
                Accuracy_List,
                AUC_List,
                AUPR_List,
                F1_List,
                P10_List,
                Precision_List=None,
                Recall_List=None,
                Ensemble=False):

    ACC_mean, ACC_std = np.mean(Accuracy_List), np.std(Accuracy_List)
    AUC_mean, AUC_std = np.mean(AUC_List), np.std(AUC_List)
    AUPR_mean, AUPR_std = np.mean(AUPR_List), np.std(AUPR_List)
    F1_mean, F1_std = np.mean(F1_List), np.std(F1_List)
    P10_mean, P10_std = np.mean(P10_List), np.std(P10_List)

    if Precision_List is not None:
        Precision_mean, Precision_std = np.mean(Precision_List), np.std(Precision_List)
    else:
        Precision_mean, Precision_std = None, None

    if Recall_List is not None:
        Recall_mean, Recall_std = np.mean(Recall_List), np.std(Recall_List)
    else:
        Recall_mean, Recall_std = None, None

    if Ensemble == False:
        print("The model's results:")
        filepath = "./{}/results.txt".format(DATASET)
    else:
        print("The ensemble model's results:")
        filepath = "./{}/ensemble_results.txt".format(DATASET)

    with open(filepath, 'w') as f:
        f.write('ACC(mean±std): {:.4f} ± {:.4f}\n'.format(ACC_mean, ACC_std))
        f.write('AUC(mean±std): {:.4f} ± {:.4f}\n'.format(AUC_mean, AUC_std))
        f.write('AUPR(mean±std): {:.4f} ± {:.4f}\n'.format(AUPR_mean, AUPR_std))
        f.write('F1(mean±std): {:.4f} ± {:.4f}\n'.format(F1_mean, F1_std))
        f.write('P@10(mean±std): {:.4f} ± {:.4f}\n'.format(P10_mean, P10_std))
        if Precision_mean is not None:
            f.write('Precision(mean±std): {:.4f} ± {:.4f}\n'.format(Precision_mean, Precision_std))
        if Recall_mean is not None:
            f.write('Recall(mean±std): {:.4f} ± {:.4f}\n'.format(Recall_mean, Recall_std))

    print('ACC(mean±std): {:.4f} ± {:.4f}'.format(ACC_mean, ACC_std))
    print('AUC(mean±std): {:.4f} ± {:.4f}'.format(AUC_mean, AUC_std))
    print('AUPR(mean±std): {:.4f} ± {:.4f}'.format(AUPR_mean, AUPR_std))
    print('F1(mean±std): {:.4f} ± {:.4f}'.format(F1_mean, F1_std))
    print('P@10(mean±std): {:.4f} ± {:.4f}'.format(P10_mean, P10_std))
    if Precision_mean is not None:
        print('Precision(mean±std): {:.4f} ± {:.4f}'.format(Precision_mean, Precision_std))
    if Recall_mean is not None:
        print('Recall(mean±std): {:.4f} ± {:.4f}'.format(Recall_mean, Recall_std))



