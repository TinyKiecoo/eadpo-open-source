import importlib
import inspect
from typing import Any, Type


def import_class(full_class_name: str) -> Type[Any]:
    parent_name, attribute = full_class_name.rsplit('.', 1)
    parent = importlib.import_module(parent_name)
    return getattr(parent, attribute)


def create_instance(full_class_name: str, **kwargs) -> Any:
    cls = import_class(full_class_name)
    # signature = inspect.signature(cls.__init__)
    # parameters = signature.parameters
    # kwargs = kwargs.copy()
    # init_parameters = dict()
    #
    # for key, parameter in parameters.items():
    #     if key == 'self':
    #         continue
    #     if key in kwargs:
    #         init_parameters[key] = kwargs.pop(key)
    #     elif parameter.default is not inspect.Parameter.empty:
    #         init_parameters[key] = parameter.default
    #     else:
    #         raise TypeError(f"Missing required parameter '{key}' for class '{full_class_name}'")

    # if kwargs:
    #     error = f"Unexpected parameters '{', '.join(kwargs.keys())}' for class '{full_class_name}'"
    #     raise TypeError(error)

    return cls(**kwargs)
