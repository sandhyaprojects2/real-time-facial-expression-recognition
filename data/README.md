# FER2013 dataset

Download the folder-based FER2013 dataset from https://www.kaggle.com/datasets/msambare/fer2013 after reviewing the dataset's terms. Extract the provided train and test folders into this directory. Each split must contain the seven class folders: angry, disgust, fear, happy, neutral, sad and surprise.

Do not merge the splits. The loader reserves 15% of the original training images for validation (seed 42). This is an image-level split, not a verified identity-disjoint split. No dataset images are included in the repository.
