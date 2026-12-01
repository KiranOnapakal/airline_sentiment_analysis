"""
run_all.py
----------
One command that reproduces every number, table and figure in the paper.

    python run_all.py              # full pipeline  (~20-30 min on a 2-core CPU)
    python run_all.py --skip-neural  # classical models only (~5 min)

Stages
  1. data_loader     : de-duplicate tweets, stratified 70/15/15 split -> data/splits/
  2. eda             : summary statistics + descriptive figures       -> results/
  3. train_classical : preprocessing ablation, grid-searched NB / LR / SVM,
                       GloVe-average LR, VADER baseline; feature_space plot
  4. train_neural    : BiLSTM and Transformer encoder (GloVe-initialised)
  5. evaluate        : test-set metrics, CIs, McNemar, confusion matrices,
                       ROC, business-insight tables & figures
"""
import argparse
import os
import time
import warnings

warnings.filterwarnings("ignore")
os.environ.setdefault("PYTHONHASHSEED", "42")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--skip-neural", action="store_true",
                    help="skip BiLSTM/Transformer training (evaluation then needs saved neural predictions)")
    args = ap.parse_args()

    from src import data_loader, eda, evaluate, feature_space, train_classical
    t0 = time.time()
    print("\n=== 1/5  Data loading & splitting ==="); data_loader.make_splits(data_loader.deduplicate(data_loader.load_raw()))
    print("\n=== 2/5  Exploratory data analysis ==="); eda.run()
    print("\n=== 3/5  Classical models ==="); train_classical.run(); feature_space.run()
    if not args.skip_neural:
        from src import train_neural
        print("\n=== 4/5  Neural models ==="); train_neural.run()
    else:
        print("\n=== 4/5  Neural models SKIPPED ===")
    print("\n=== 5/5  Evaluation ==="); evaluate.run()
    print(f"\nDone in {(time.time() - t0) / 60:.1f} min. Tables -> results/tables, figures -> results/figures")


if __name__ == "__main__":
    main()
