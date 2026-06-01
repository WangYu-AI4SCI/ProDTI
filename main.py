import argparse
from RunModel import run_model
from model import PRODTI

p = argparse.ArgumentParser()
p.add_argument("dataset", choices=["DrugBank", "GPCRs", "ion_channel", "BioSNAP"])
p.add_argument("-s", "--seed", type=int, default=114514)
a = p.parse_args()

run_model(SEED=a.seed, DATASET=a.dataset, MODEL=PRODTI, K_Fold=1, LOSS="CrossEntropy")

