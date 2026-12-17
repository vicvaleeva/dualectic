# Phosphorus fits

The four separately trained fits behind the simulations of the paper. Training:
`bench/jobs/train_all.sh`, on the phosphorus data of V. L. Deringer, M. A. Caro and G. Csányi,
Nat. Commun. 11, 5461 (2020), CC-BY-4.0.

```python
from dualectic import Calculator, train

model, species, e0, meta = train.load("simulations/fits/phosphorus-n4/best.pt")
atoms.calc = Calculator(model, species=species)  # energies without the free-atom part e0, in eV
```

| fit | terms | sha256, first 16 digits | sha256 of the file used in the runs |
|---|---|---|---|
| `phosphorus-sr` | ACE alone | `83823355c5b10dfa` | `d0c0a1421e3b0721` |
| `phosphorus-n2` | ACE and ring order 2 | `36c56ced788ab284` | `5a86080e48225ef1` |
| `phosphorus-n3` | ACE and ring orders 2, 3 | `f2df78f08e65b870` | `04d62d4f9e81651a` |
| `phosphorus-n4` | ACE and ring orders 2, 3, 4 | `ccf5fd5e01146c69` | `5bde15587dce334f` |

The files here are copies of the ones used in the runs without the directory of the training run;
parameters and settings are identical. A relaxed start (`start.npz`, `start_<hash>.npz`) made with
the original file belongs to the hash in the last column and is computed again for these copies.
