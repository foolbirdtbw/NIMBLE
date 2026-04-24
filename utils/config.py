import argparse

DATASET_DEFAULTS = {
    'streamspot': {
        'num_hidden': 256,
        'max_epoch': 5,
        'num_layers': 4,
        'batch_size': 12,
    },
    'wget': {
        'num_hidden': 256,
        'max_epoch': 2,
        'num_layers': 4,
        'batch_size': 1,
    },
    'trace': {
        'num_hidden': 64,
        'max_epoch': 50,
        'num_layers': 3,
        'batch_size': None,  # entity-level uses dynamic batch
    },
    'theia': {
        'num_hidden': 64,
        'max_epoch': 50,
        'num_layers': 3,
        'batch_size': None,
    },
    'cadets': {
        'num_hidden': 64,
        'max_epoch': 50,
        'num_layers': 3,
        'batch_size': None,
    },
}

DEFAULT_FALLBACK = {
    'num_hidden': 64,
    'max_epoch': 50,
    'num_layers': 3,
    'batch_size': None,
}


def get_dataset_defaults(dataset_name):
    """Get default hyperparameters for a dataset.

    Returns a dict of hyperparameters. CLI-specified values take priority.
    """
    defaults = DATASET_DEFAULTS.get(dataset_name, DEFAULT_FALLBACK)
    return dict(defaults)


def build_args():
    parser = argparse.ArgumentParser(description="MAGIC")
    parser.add_argument("--dataset", type=str, default="wget")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.001,
                        help="learning rate")
    parser.add_argument("--weight_decay", type=float, default=5e-4,
                        help="weight decay")
    parser.add_argument("--negative_slope", type=float, default=0.2,
                        help="the negative slope of leaky relu for GAT")
    parser.add_argument("--mask_rate", type=float, default=0.5)
    parser.add_argument("--alpha_l", type=float, default=3, help="`pow` index for `sce` loss")
    parser.add_argument("--optimizer", type=str, default="adam")
    parser.add_argument("--loss_fn", type=str, default='sce')
    parser.add_argument("--pooling", type=str, default="mean")
    args = parser.parse_args()
    return args
