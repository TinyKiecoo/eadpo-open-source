def print_hyperparameters(hyperparameters: dict, indent=0):
    for key, value in hyperparameters.items():
        print('  ' * indent + str(key) + ':', end=' ')
        if isinstance(value, dict):
            print()
            print_hyperparameters(value, indent + 1)
        else:
            print(value)
