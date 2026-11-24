"""Contact-map normalization shared by sampling paths."""


def normalize_contact(x, mean: float, std: float):
    return (x - mean) / std


def denormalize_contact(x, mean: float, std: float):
    return x * std + mean
