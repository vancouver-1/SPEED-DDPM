# config.py
cfg={
    'train_path':"train.txt",#训练集路径
    'test_path':"test.txt",#测试集路径
    'epoch':30,#训练次数
    'batch_size':256,
    'learning_rate':4e-4, # 之前训练了很多次，效果比较好的时候学习率为8e-4
    'load_path':"",#加载的模型路径，如果训练一半继续训练就要加这个东西，同时这里的权重文件也是test时候的权重文件，不加载请保留""
    'log_path': "./log",#存储路径，log和权重文件./log/last_200000.pth
    'name':"total.xlsx",
    # 'name':"test.xlsx",
    'weatherList':["多云天","雨天","晴天"],
}
mnet={
    'name': 'mobilenet0.25',
    'return_layers': {'stage1': 1, 'stage2': 2, 'stage3': 3},
    'in_channel': 32,
    'out_channel': 256
}
cfg_mnet = {**mnet,**cfg}#将字典合并