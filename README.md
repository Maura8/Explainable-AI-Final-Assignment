import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import warnings

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
from sklearn.inspection import permutation_importance
from scipy.stats import spearmanr
from scipy.stats import mannwhitneyu

data = pd.read_csv("diabetes.csv")
