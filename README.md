# Task-20-Convolutional-Networks-Sequence-Models-RNNs-LSTM-GRU-1D-Convolutions-WaveNet-
# Task 20: Convolutional Networks, Sequence Models, RNNs, LSTM/GRU, 1D Convolutions & WaveNet

Eight hands-on TensorFlow/Keras notebooks (Phases 1-8) covering convolutional networks, detection/segmentation, recurrent networks and WaveNet-style sequence models.

## Notebooks

| # | Notebook | Topics |
|---|----------|--------|
| 1 | `01_phase1_convolutional_layers` | Convolution by hand (Eq. 14-1), `SAME` vs `VALID`, `Conv2D`, `conv_stats` helper, memory/cost example |
| 2 | `02_phase2_pooling_and_cnn` | Pooling layers, Fashion MNIST CNN (3 seeds), data augmentation, pooling/GAP ablation |
| 3 | `03_cnn_architectures` | LeNet-5, AlexNet, Inception, VGG, ResNet, Xception, SENet, matched-budget experiment |
| 4 | `04_resnet_pretrained_transfer` | `ResidualUnit`, ResNet-34, SE variant, pretrained ResNet50, Flowers transfer learning |
| 5 | `05_detection_and_segmentation` | IoU, NMS, AP/mAP, FCN detection grid, YOLO arithmetic, transposed convs, toy detector |
| 6 | `06_rnns_and_forecasting` | RNN by hand vs `SimpleRNN`, baselines, deep/seq-to-seq RNNs, MC Dropout forecasting |
| 7 | `07_lstm_gru_stable_training` | Unstable gradients, BatchNorm vs LayerNorm, LSTM/GRU equations verified in NumPy |
| 8 | `08_conv1d_wavenet_capstones` | Conv1D + GRU, causal/dilated WaveNet, sequence bake-off, Flowers classifier + model card |

## Setup

```bash
pip install tensorflow numpy pandas matplotlib scikit-learn tensorflow-datasets pillow jupyter
jupyter notebook
```

A GPU runtime (for example Google Colab) is recommended for notebooks 4 and 8.

## Notes

- Notebooks 2, 4 and 8 were last executed offline. Where a dataset or weight download failed, they fell back to synthetic data or random weights and printed a `###` banner. Those numbers only check that the code works. Re-run with internet access for real results.
- Each notebook is self-contained and can be run top to bottom.
