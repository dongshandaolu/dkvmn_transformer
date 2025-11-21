import pandas as pd
import numpy as np
from matplotlib import pyplot as plt


data = pd.read_csv('data/assist2009_raw/skill_builder_data_corrected_collapsed.csv', encoding='ISO-8859-1', low_memory=False)
count_prob = data["problem_id"].nunique()
print(count_prob)

count_user = data["user_id"].nunique()
print(count_user)

