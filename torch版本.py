import torch

if torch.cuda.is_available():
    for i in range(torch.cuda.device_count()):
        name = torch.cuda.get_device_name(i)
        total_mem = torch.cuda.get_device_properties(i).total_memory / 1024 / 1024  # 单位MB
        print(f"GPU {i}: {name}, 显存: {total_mem:.0f} MB")
else:
    print("未检测到可用的CUDA GPU。")
