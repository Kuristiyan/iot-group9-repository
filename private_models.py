# Written by Ethan Mathieu Grajo
# SID - 696419

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.dummy import DummyRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score, KFold
import matplotlib.pyplot as plt
import os
import plotly.graph_objects as go
import numpy as np


script_dir = os.path.dirname(os.path.abspath(__file__)) # used, because of a problem with vsc, where the working directory is the parent directory and disables the use of relative paths within a child folder.
file_path = os.path.join(script_dir, "private_dataset.csv")

df = pd.read_csv(file_path)

df.columns = df.columns.str.lower() # standardizes data by turning every column lowercase
features = ['screen_time', 'caffeine_intake', 'physical_activity', 'sleep_duration']
x = df[features]
y = df['sleep_quality']

X_train, X_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=42)

## linear model ##
linear = LinearRegression().fit(X_train, y_train)
y_pred = linear.predict(X_test)

lin_MAE = mean_absolute_error(y_test, y_pred)
lin_MSE = mean_squared_error(y_test, y_pred)

print(f"{"-"*15} linear regression {"-"*15}")
print(f"MAE = {lin_MAE}\nMSE = {lin_MSE}")

## random forest score ##
forest = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
forest_pred = forest.predict(X_test)

forest_MAE = mean_absolute_error(y_test, forest_pred)
forest_MSE = mean_squared_error(y_test, forest_pred)

print(f"{"-"*15} random forest regression {"-"*15}")
print(f"MAE = {forest_MAE}\nMSE = {forest_MSE}")

## baseline score ##
baseline = DummyRegressor(strategy='mean').fit(X_train, y_train)
base_pred = baseline.predict(X_test)

base_MAE = mean_absolute_error(y_test, base_pred)
base_MSE = mean_squared_error(y_test, base_pred)

print(f"{"-"*15} baseline {"-"*15}")
print(f"MAE = {base_MAE}\nMSE = {base_MSE}")
print("Model R²:", linear.score(X_test, y_test))

#r^2 score
cv = KFold(n_splits=5, shuffle=True, random_state=42)
scores = cross_val_score(LinearRegression(), x, y, cv=cv, scoring='r2')
print(scores.mean())

# correlation heatmap #
bg = '#1b1b1b'
fg = 'white'
cols = ['sleep_quality', 'screen_time', 'caffeine_intake', 'physical_activity', 'sleep_duration']
corr = df[cols].corr(method='spearman')
fig = go.Figure(data=go.Heatmap(
    z=corr.values,
    x=corr.columns,
    y=corr.columns,
    zmin=-1, zmax=1, zmid=0,
    colorscale='RdBu_r',
    texttemplate='%{z:.2f}',
    textfont=dict(size=20),
    xgap=2, ygap=2,
))
fig.update_layout(
    paper_bgcolor=bg,
    plot_bgcolor=bg,
    font=dict(color=fg),
    yaxis=dict(autorange='reversed'),
)
fig.show()

# mae graph
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor': '#1b1b1b',
    'axes.facecolor': '#1b1b1b',
    'savefig.facecolor': '#1b1b1b',
    'savefig.edgecolor': '#1b1b1b'
})
custom_colors = {'Female': '#ef767a', "Male": "#456990", 'Other': '#49beaa'}

model_names = ['Baseline', 'Linear Regression', 'Random Forest']
mae = [base_MAE, lin_MAE, forest_MAE]
colors = ['#8a8a8a', '#456990', '#456990']
plt.figure(figsize=(7, 6))
bars = plt.bar(model_names, mae, width=0.8, color=colors, edgecolor='white', linewidth=0.8)
plt.bar_label(bars, fmt='%.2f', padding=4)
plt.ylabel('Mean Absolute Error')
plt.title('Private dataset: MAE by model')
plt.ylim(0, max(mae) * 1.2)
plt.show()

#r^2 table
scores = np.array(scores)
labels = [f'Fold {i}' for i in range(1, 6)]
colors = ['#456990' if s >= 0 else '#ef767a' for s in scores]

plt.figure(figsize=(8, 6))
bars = plt.bar(labels, scores, width=0.75, color=colors,
               edgecolor='white', linewidth=0.8)
plt.bar_label(bars, fmt='%.2f', padding=4)
plt.axhline(0, color='white', linewidth=1)
plt.axhline(scores.mean(), color='#49beaa', linestyle='--', label=f'Mean R² = {scores.mean():.2f}')

plt.ylabel('R²')
plt.ylim(-0.5, 0.8)
plt.legend()
plt.show()
