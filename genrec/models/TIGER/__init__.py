__all__ = ["TIGER", "TIGERTokenizer", "TIGERTrainer"]


def __getattr__(name):
    modules = {
        "TIGER": ("model", "TIGER"),
        "TIGERTokenizer": ("tokenizer", "TIGERTokenizer"),
        "TIGERTrainer": ("trainer", "TIGERTrainer"),
    }
    if name not in modules:
        raise AttributeError(name)
    from importlib import import_module

    module_name, attribute = modules[name]
    module = import_module(f"{__name__}.{module_name}")
    return getattr(module, attribute)
