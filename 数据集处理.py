import openpyxl
import numpy as np
from matplotlib import pyplot
import matplotlib as mpl

path = "A榜-训练集_分布式光伏发电预测_气象变量数据.xlsx"
wb = openpyxl.load_workbook(path)
sheet = wb[path[:-5]]

max_row = sheet.max_row
max_column = sheet.max_column

# 用来查找数据集中时间点不连续的点。
def repair():
    h = [i for i in range(24)]
    m = [i*15 for i in range(4)]
    a = 0
    b = 0
    i = 2
    while 1:
        cell = sheet.cell(i,2).value # 可以用cell==None判断数据是否为空
        if cell is None:
            break
        for j in range(1,max_column+1):
            if sheet.cell(i,j).value is None:
                print("此处存在空",i,j)
        temp_h = cell.hour
        temp_m = cell.minute
        if temp_h!=h[a] or temp_m!=m[b]:
            print(i)
            break
        b = b + 1
        if b == 4:
            b = 0
            a = a+1
        a = a%24
        i = i + 1
# repair() # 运行过了


path = "A榜-训练集_分布式光伏发电预测_实际功率数据.xlsx"
wb_power = openpyxl.load_workbook(path)
sheet_power = wb_power[path[:-5]]

max_row_power = sheet_power.max_row
max_column_power = sheet_power.max_column



# 倍率 mul_f = [None,80,120,120,120,80,6000,3000,80,8000]
def get_power():

    power_dict = [{} for _ in range(10)]
    i = 2
    while 1:
        cell_f = sheet_power.cell(i, 1).value
        if cell_f is None:
            break

        cell_f = int(cell_f[1])
        # 获取时间
        cell_time = sheet_power.cell(i, 3).value  # 可以用cell==None判断数据是否为空

        temp = []
        count = 0
        loc = []
        for j in range(4, max_column_power + 1):
            if sheet_power.cell(i, j).value is None:
                temp.append("nan")
                count += 1
                loc.append(j-4)
            else:
                temp.append(sheet_power.cell(i, j).value)

        if count and count<10:
            for k in range(len(loc)):
                pre = max(0,loc[k]-1)
                post = min(len(temp)-1,loc[k]+1)
                if temp[pre]!="nan" and temp[post]!="nan":
                    temp[loc[k]] = (temp[pre]+temp[post]) / 2
                elif temp[pre]!="nan":
                    temp[loc[k]] = temp[pre]

        temp_y = cell_time.year
        temp_m = cell_time.month
        temp_d = cell_time.day
        power_dict[cell_f][(temp_y,temp_m,temp_d)] = temp
        # print((i,cell_f,temp_y,temp_m,temp_d,count))
        i += 1
    return power_dict

power_dict = get_power()

# 写入
sheet.cell(row=1,column=max_column+1,value="power")



i = 2
while 1:
    cell_f = sheet.cell(i, 1).value
    if cell_f is None:
        break
    cell_f = int(cell_f[1])
    cell_time = sheet.cell(i,2).value # 可以用cell==None判断数据是否为空

    temp_y = cell_time.year
    temp_m = cell_time.month
    temp_d = cell_time.day
    # print((i, cell_f, temp_y, temp_m, temp_d))
    if (temp_y, temp_m, temp_d) in power_dict[cell_f]:
        power = power_dict[cell_f][(temp_y, temp_m, temp_d)]
    else:
        print((i,cell_f, temp_y, temp_m, temp_d), "未找到功率")
        power = ["nan" for _ in range(96)]
    if len(power)!=96:
        print(f"error in {i}")
        break
    for item in power:
        sheet.cell(row=i, column=max_column + 1, value=item)
        i += 1
    # if i>500:
    #     break


wb.save("test.xlsx")


print("over")
