# PTB-XL main V2 loss figure

Training dynamics of the selected V2 model on PTB-XL. Unweighted cross-entropy was evaluated in evaluation mode at the end of each epoch on the training (folds 1-8), validation (fold 9), and test (fold 10) sets. The dotted line marks the checkpoint selected by the highest validation macro-F1 (epoch 11; 0.4955). The dashed line marks early stopping at epoch 23 after 12 consecutive epochs without a strict improvement in validation macro-F1. Test loss was monitored for diagnostic purposes and was not used for model selection or early stopping. All recorded observations are shown without smoothing.

The training curve uses `train_eval_loss`, which has the same unweighted cross-entropy definition as validation and test. The separately saved `train_loss` is the online, class-weighted optimization objective and is not shown. The selected checkpoint is determined by validation macro-F1, not by minimum loss.
