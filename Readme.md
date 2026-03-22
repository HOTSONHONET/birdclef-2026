# How to train

#### Spectrogram Classifier

```
python code/train.py \                                                                     
  --arch-type spectrogram_classifier \
  --backbone tf_efficientnetv2_b0 \
  --epochs 1 \
  --batch-size 16 \
  --lr 1e-3 \
  --clip-duration 5.0 \
  --num-workers 8

```

#### TwoHeadSpectrogram Classifier

```
python code/train.py \                                                                     
  --arch-type twoheadspectrogram_classifier \
  --backbone tf_efficientnetv2_b0 \
  --epochs 1 \
  --batch-size 16 \
  --lr 1e-3 \
  --clip-duration 10.0 \
  --num-workers 8

```