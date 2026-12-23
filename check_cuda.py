import torch

print("Версия PyTorch:", torch.__version__)
print("CUDA доступна:", torch.cuda.is_available())
print("Версия CUDA PyTorch:", torch.version.cuda)

if torch.cuda.is_available():
    print("Видеокарта:", torch.cuda.get_device_name(0))
    print("Количество видеокарт:", torch.cuda.device_count())
else:
    print("PyTorch пока не видит видеокарту NVIDIA")
