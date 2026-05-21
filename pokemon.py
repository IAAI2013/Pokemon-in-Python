import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split

df = pd.read_csv('pokemon_data.csv')
df.head()
df.info()
df.describe()

lb = LabelEncoder()

df['classification'] = lb.fit_transform(df['classfication'])
df['defense'] = lb.fit_transform(df['defense'])
df

df.info()

"""Feature Selection"""
df = df.drop(['Unnamed: 0', 'against_water', 'attack'], axis=1)
df.shape

"""Train Test Split"""
y = df.pop('is_legendary')
X = df

X.shape, y.shape

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

"""Feature Scaling"""
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

X_train