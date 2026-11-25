from .common import train_one

def run(data, selected_features):
    return train_one(data, selected_features, 'cleveland', 'sklearn')
