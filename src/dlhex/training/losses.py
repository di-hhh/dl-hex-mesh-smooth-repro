def displacement_mse(prediction, target):
    """Eq. (12): sum of three squared components, averaged across samples."""
    return (prediction - target).square().sum(dim=-1).mean()
