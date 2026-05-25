import os
from os import PathLike
from os.path import dirname

PROJECT_DIR = dirname(dirname(__file__))


def set_working_directory(directory: PathLike[str] | str = PROJECT_DIR):
    os.chdir(directory)
