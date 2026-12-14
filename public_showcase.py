import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

# Set dark background color for all graphs
plt.style.use('dark_background')
plt.rcParams.update({
    'figure.facecolor': '#1b1b1b',
    'axes.facecolor': '#1b1b1b',
    'savefig.facecolor': '#1b1b1b',
    'savefig.edgecolor': '#1b1b1b'
})

df = pd.read_csv('student_sleep_patterns.csv')

# Palette optimized for dark background
custom_colors = {'Female': '#ef767a', "Male": "#456990", 'Other': '#49beaa'}

# Sleep duration distribution by gender
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Sleep_Duration', hue='Gender', multiple='stack', bins=20, palette=custom_colors)
plt.title('Sleep Duration Distribution by Gender')
plt.xlabel('Sleep Duration (Hours)')
plt.ylabel('Count')
plt.savefig('sleep_duration.png', bbox_inches='tight', pad_inches=0.1, dpi=300)
plt.show()

#Screen time distribution by gender
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Screen_Time', hue='Gender', multiple='stack', bins=20, palette=custom_colors)
plt.title('Screen Time Distribution by Gender')
plt.xlabel('Screen Time (Hours)')
plt.ylabel('Count')
plt.savefig('screen_time.png', bbox_inches='tight', pad_inches=0.1, dpi=300)
plt.show()

#Caffeine intake distribution by gender
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Caffeine_Intake', hue='Gender', multiple='stack', bins=20, palette=custom_colors)
plt.title('Caffeine Intake Distribution by Gender')
plt.xlabel('Caffeine Intake (Cups)')
plt.ylabel('Count')
plt.savefig('caffeine_intake.png', bbox_inches='tight', pad_inches=0.1, dpi=300)
plt.show()

# Physical activity distribution by gender
plt.figure(figsize=(10, 6))
sns.histplot(data=df, x='Physical_Activity', hue='Gender', multiple='stack', bins=20, palette=custom_colors)
plt.title('Physical Activity Distribution by Gender')
plt.xlabel('Physical Activity (Minutes)')
plt.ylabel('Count')
plt.savefig('physical_activity.png', bbox_inches='tight', pad_inches=0.1, dpi=300)
plt.show()
