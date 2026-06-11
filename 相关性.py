import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 读取菜品销售量数据
filepath = 'total.xlsx'
cor = pd.read_excel(filepath)
print('相关系数矩阵为：\n', cor.corr().round(4))

# 绘制相关性热力图
plt.subplots(figsize=(8, 8))  # 设置画面大小
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
sns.heatmap(cor.corr(), annot=True, fmt=".4f",vmax=1, square=True, cmap="Blues")
plt.title('相关性热力图')
plt.show()

