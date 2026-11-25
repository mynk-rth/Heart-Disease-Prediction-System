import importlib

def train_one(data, selected_features, dataset_kind, model_kind):
    if dataset_kind == "cleveland" and model_kind == "sklearn":
        module = importlib.import_module("mymodel_code.1988_Cleveland_Heart_Disease_Dataset")
    elif dataset_kind == "combined" and model_kind == "sklearn":
        module = importlib.import_module("mymodel_code.2021_Combined_Heart_Disease_Dataset")
    elif dataset_kind == "cleveland" and model_kind == "custom":
        module = importlib.import_module("mymodel_code.heart_1988")
    elif dataset_kind == "combined" and model_kind == "custom":
        module = importlib.import_module("mymodel_code.heart_2021")
    else:
        raise ValueError("Unknown dataset/model combination.")
    return module.train_model(data, selected_features)
