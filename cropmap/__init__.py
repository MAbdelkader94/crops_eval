"""cropmap: production of annual crop maps from HLS imagery with several models.

    hls       HLS S30 scenes of three seasonal windows on the evaluation grid
    chips     index of 224 pixel chips with their labels, validity and hydrologic unit
    splits    held-out years, held-out subbasins, label budgets
    datasets  chips as tensors for training
    models    foundation model encoders, U-Net, released checkpoint
    train     one training run, resumable
    predict   wall-to-wall maps of a run
    lgbm      pixel classifier
    runs      the experiment matrix of experiments.yaml
    compare   paired comparison of map products

The maps are evaluated with the package hlseval of the same repository.
"""
__version__ = "0.1.0"
