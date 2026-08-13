from registry import DATASET, LOSS, MODEL, get_method


def create_model(name: str, **kwargs):
    model_class = MODEL.get(name)
    return model_class(**kwargs)


def create_dataset(name: str, **kwargs):
    dataset_class = DATASET.get(name)
    return dataset_class(**kwargs)


def create_loss(name: str, **kwargs):
    loss_class = LOSS.get(name)
    return loss_class(**kwargs)


def create_method(name: str, **kwargs):
    method_class = get_method(name)
    return method_class(**kwargs)
