import os

import csv
import time
import numpy as np

from datasets.dataset_survival import Generic_MIL_Survival_Dataset
from utils.options import parse_args
from utils.util import get_split_loader, set_seed

from utils.loss import define_loss
from utils.optimizer import define_optimizer
from utils.scheduler import define_scheduler


def _to_list(value):
    if value is None:
        return None
    if hasattr(value, "tolist"):
        return value.tolist()
    return list(value)


def _build_preprocessing_metadata(args, dataset, train_dataset, val_dataset, fold, split_csv_path):
    scaler = getattr(train_dataset, "scaler", None)
    scaler_metadata = None
    if scaler is not None:
        scaler_metadata = {
            "feature_columns": list(getattr(train_dataset, "genomic_feature_columns", train_dataset.genomic_features.columns.tolist())),
            "mean": _to_list(getattr(scaler, "mean_", None)),
            "scale": _to_list(getattr(scaler, "scale_", None)),
            "var": _to_list(getattr(scaler, "var_", None)),
            "n_features_in": int(getattr(scaler, "n_features_in_", 0)),
            "n_samples_seen": int(getattr(scaler, "n_samples_seen_", 0)),
        }

    label_mapping = []
    for key, value in dataset.label_dict.items():
        label_mapping.append({
            "disc_label": int(key[0]),
            "censorship": int(key[1]),
            "label": int(value),
        })

    return {
        "dataset": args.dataset,
        "fold": int(fold),
        "split_csv": split_csv_path,
        "modal": args.modal,
        "model": args.model,
        "fusion": args.fusion,
        "model_size": args.model_size,
        "n_bins": 4,
        "label_col": dataset.label_col,
        "q_bins": _to_list(dataset.bins),
        "label_dict": label_mapping,
        "metadata_columns": list(dataset.metadata),
        "genomic_feature_columns": list(getattr(train_dataset, "genomic_feature_columns", train_dataset.genomic_features.columns.tolist())),
        "signature_columns": list(dataset.signatures.columns) if dataset.signatures is not None else [],
        "omic_names": [list(omic) for omic in getattr(train_dataset, "omic_names", [])],
        "omic_sizes": [int(size) for size in getattr(train_dataset, "omic_sizes", [])],
        "scaler": scaler_metadata,
        "risk_score": {
            "definition": "-sum(S)",
            "source": "models.cmta.engine.Engine.train/validate",
        },
    }


def main(args):
    # set random seed for reproduction
    set_seed(args.seed)

    # create results directory
    results_dir = "./results/{dataset}/[{model}]-[{fusion}]-[{alpha}]-[{time}]".format(
        dataset=args.dataset,
        model=args.model,
        fusion=args.fusion,
        alpha=args.alpha,
        time=time.strftime("%Y-%m-%d]-[%H-%M-%S"),
    )
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)

    # 5-fold cross validation
    header = ["folds", "fold 0", "fold 1", "fold 2", "fold 3", "fold 4", "mean", "std"]
    best_epoch = ["best epoch"]
    best_score = ["best cindex"]

    # start 5-fold CV evaluation.
    for fold in range(5):
        # build dataset
        dataset = Generic_MIL_Survival_Dataset(
            csv_path="./csv/%s_all_clean.csv" % (args.dataset),
            modal=args.modal,
            OOM=args.OOM,
            apply_sig=True,
            data_dir=args.data_root_dir,
            shuffle=False,
            seed=args.seed,
            patient_strat=False,
            n_bins=4,
            label_col="survival_months",
        )
        split_dir = os.path.join("./splits", args.which_splits, args.dataset)
        split_csv_path = "{}/splits_{}.csv".format(split_dir, fold)
        train_dataset, val_dataset = dataset.return_splits(
            from_id=False, csv_path=split_csv_path
        )
        train_loader = get_split_loader(
            train_dataset,
            training=True,
            weighted=args.weighted_sample,
            modal=args.modal,
            batch_size=args.batch_size,
        )
        val_loader = get_split_loader(
            val_dataset, modal=args.modal, batch_size=args.batch_size
        )
        print(
            "training: {}, validation: {}".format(len(train_dataset), len(val_dataset))
        )

        # build model, criterion, optimizer, schedular
        if args.model == "cmta":
            from models.cmta.network import CMTA
            from models.cmta.engine import Engine

            print(train_dataset.omic_sizes)
            model_dict = {
                "omic_sizes": train_dataset.omic_sizes,
                "n_classes": 4,
                "fusion": args.fusion,
                "model_size": args.model_size,
            }
            model = CMTA(**model_dict)
            criterion = define_loss(args)
            optimizer = define_optimizer(args, model)
            scheduler = define_scheduler(args, optimizer)
            preprocessing_metadata = _build_preprocessing_metadata(
                args, dataset, train_dataset, val_dataset, fold, split_csv_path
            )
            engine = Engine(args, results_dir, fold, preprocessing_metadata=preprocessing_metadata)
        else:
            raise NotImplementedError(
                "Model [{}] is not implemented".format(args.model)
            )
        # start training
        score, epoch = engine.learning(
            model, train_loader, val_loader, criterion, optimizer, scheduler
        )
        # save best score and epoch for each fold
        best_epoch.append(epoch)
        best_score.append(score)

    # finish training
    # mean and std
    best_epoch.append("~")
    best_epoch.append("~")
    best_score.append(np.mean(best_score[1:6]))
    best_score.append(np.std(best_score[1:6]))

    csv_path = os.path.join(results_dir, "results.csv")
    print("############", csv_path)
    with open(csv_path, "w", encoding="utf-8", newline="") as fp:
        writer = csv.writer(fp)
        writer.writerow(header)
        writer.writerow(best_epoch)
        writer.writerow(best_score)


if __name__ == "__main__":
    args = parse_args()
    results = main(args)
    print("finished!")
