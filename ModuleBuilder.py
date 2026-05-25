import inspect
import torch.nn as nn
from utils.importer import import_class


class ModuleBuilder:
    ALIAS = {
        'AnomalyPerceptionPolicy': 'time_series_models.AnomalyPerceptionPolicy.AnomalyPerceptionPolicy',
        'Autoformer': 'time_series_models.Autoformer.Autoformer',
        'FEDformer': 'time_series_models.FEDformer.FEDformer',
        'TimesNet': 'time_series_models.TimesNet.TimesNet',
        'TranAD': 'time_series_models.TranAD.TranAD',
        'sarsa': 'rl_detectors.SarsaDetector.SarsaDetector',
        'dqn': 'rl_detectors.DqnDetector.DqnDetector',
        'attention_dqn': 'rl_detectors.AttentionDqnDetector.AttentionDqnDetector',
        'ppoft': 'rl_detectors.PPOFTDetector.PPOFTDetector',
    }

    @classmethod
    def build_module(cls, module: str, **hyperparameters) -> nn.Module:
        if module in cls.ALIAS:
            module = cls.ALIAS[module]
        module_cls = import_class(module)
        if not issubclass(module_cls, nn.Module):
            raise TypeError(f"Module class '{module}' must be a subclass of torch.nn.Module")
        hyperparameters = hyperparameters.copy()
        signature = inspect.signature(module_cls.__init__)
        parameters = signature.parameters
        init_parameters = {}

        for key, value in parameters.items():
            if key == 'self':
                continue
            if key in hyperparameters:
                param_value = hyperparameters.pop(key)
                if isinstance(param_value, dict) and 'module' in param_value:
                    param_value = cls.build_module(param_value['module'], **param_value.get('hyperparameters', {}))
                init_parameters[key] = param_value
            elif value.default is not inspect.Parameter.empty:
                init_parameters[key] = value.default
            else:
                raise ValueError(f"Missing required parameter '{key}' for model '{module}'")

        if hyperparameters:
            error = f"Unexpected hyperparameters '{', '.join(hyperparameters.keys())}' for module '{module}'"
            raise ValueError(error)

        return module_cls(**init_parameters)
