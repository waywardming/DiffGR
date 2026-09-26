__all__ = [
    'DIFF_GRM',
    'DIFF_GRMTokenizer', 
    'DIFF_GRMTrainer',
    'DIFF_GRMEvaluator',
    'collate_fn_train',
    'collate_fn_val', 
    'collate_fn_test'
]


def __getattr__(name):
    modules = {
        "DIFF_GRM": ("model", "DIFF_GRM"),
        "DIFF_GRMTokenizer": ("tokenizer", "DIFF_GRMTokenizer"),
        "DIFF_GRMTrainer": ("trainer", "DIFF_GRMTrainer"),
        "DIFF_GRMEvaluator": ("evaluator", "DIFF_GRMEvaluator"),
        "collate_fn_train": ("collate", "collate_fn_train"),
        "collate_fn_val": ("collate", "collate_fn_val"),
        "collate_fn_test": ("collate", "collate_fn_test"),
    }
    if name not in modules:
        raise AttributeError(name)
    from importlib import import_module

    module_name, attribute = modules[name]
    module = import_module(f"{__name__}.{module_name}")
    return getattr(module, attribute)
