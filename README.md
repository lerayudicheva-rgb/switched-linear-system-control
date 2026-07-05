# Neural Network Based Control of Switched Linear Systems with Input Delay

Bachelor thesis project on stabilization of switched linear systems with delayed control and neural-network-based mode recognition.

## Project idea

The project studies a switched linear system with input delay. The system is discretized, stabilizing controllers are constructed for different modes, and a neural network is used to recognize the current mode and select the corresponding controller.

## Technologies

- Python
- NumPy
- SciPy
- PyTorch
- scikit-learn
- Matplotlib

## Main components

- exact discretization of continuous-time systems;
- extended discrete system for input delay;
- controller synthesis for different modes;
- dataset generation for mode recognition;
- neural network classifier;
- closed-loop simulation with predicted switching modes.

## Repository structure

```text
src/        Python scripts and trained model files
figures/    Output plots
results/    Text results from simulations and computations
```

## How to run

Install dependencies:

```bash
pip install -r requirements.txt
```

Run scripts from the `src` folder:

```bash
cd src
python train_nn3.py
python switching_nn_control.py
```

## Notes

The project was prepared as part of a bachelor's thesis in mathematics, with focus on mathematical modeling, control systems, Python implementation and neural network classification.
