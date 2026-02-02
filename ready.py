import pandas as pd
pd.set_option('display.max_colwidth', None)

data = pd.read_csv('skeleton_code 2/data/train.csv')
print(data[20:40])
