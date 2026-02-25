import torch
from optimizers.afsa_ga_pso import AFSAPSO
from utils.data_loader import get_cifar10_dataloaders

if __name__ == "__main__":

    print(f"CUDA disponível: {torch.cuda.is_available()}")
    print(f"Número de GPUs: {torch.cuda.device_count()}")

    train_loader, val_loader, test_loader, classes = get_cifar10_dataloaders()

    optimizer = AFSAPSO(
        population_size=2,
        max_iter=3,
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        classes=classes,
        lambda_param=0.85,
        afsa_params={'visual': 1.5, 'step': 0.3, 'try_times': 3, 'max_iter': 15},
        architectures_to_optimize=['CNN']#, 'ResNet', 'EfficientNet', 'MobileNet']
    )

    best_architecture, best_params, best_fitness = optimizer.optimize()

    print(f"\nMelhor arquitetura encontrada: {best_architecture}")
    print(f"Parâmetros da melhor arquitetura: {best_params}")
    print(f"Melhor valor de fitness (OACE): {best_fitness}")
