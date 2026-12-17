"""Training of ACE plus long range on labelled structures (energies, forces, optional stress).

Command line: python -m dualectic.train --help. In Python: data.read, new_model, then train_model;
load and save read and write model files.
"""

from dualectic.train import data
from dualectic.train.core import Frame, load, save
from dualectic.train.loop import Settings, train_model
from dualectic.train.models import new_model

__all__ = ["Frame", "Settings", "data", "load", "new_model", "save", "train_model"]
