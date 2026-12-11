### Diksha Uniyal (@Diksha-Binary-Ninja)

| Field | Entry |
|---|---|
| Role | Neural Model Owner |
| Files I own | `src/neural.py`, neural model training and evaluation outputs, loss log, training curve and related documentation |
| Pull requests I authored | Add actual PR numbers |
| Pull requests I reviewed | Add actual PR numbers |
| Decisions I own | Neural architecture selection, training configuration, loss function, stopping rule and final neural model selection |
| The one number I will defend, and its file | Validation macro-F1 of the selected neural model – `results/val/neural.json` (fill in the actual measured value) |
| My chapter in the main video (start time) | Add your video chapter start time |

### My contributions

1. **Neural model implementation:** Responsible for implementing the neural-network-based intent classification model in `src/neural.py`.

2. **Model training:** Responsible for training the neural model using the prepared training dataset and evaluating its performance on the validation dataset.

3. **Training configuration:** Responsible for selecting and documenting the model architecture, hyperparameters, optimiser, learning rate, batch size and loss function.

4. **Loss monitoring:** Responsible for recording training and validation loss across epochs to monitor model learning and identify overfitting.

5. **Training curves:** Responsible for generating and analysing loss curves to understand model convergence and training behaviour.

6. **Stopping rule:** Responsible for defining the stopping criterion using validation performance to avoid unnecessary training and overfitting.

7. **Model selection:** Responsible for evaluating the neural model against the baseline and contributing numerical evidence for the final model-selection decision.

8. **Documentation:** Responsible for documenting the neural model configuration, training results, validation performance and model-selection reasoning.

### Evidence files

- `src/neural.py`
- Neural model loss log
- Neural model training curve
- `results/val/neural.json`
- Relevant entries in `docs/DECISIONS.md`

