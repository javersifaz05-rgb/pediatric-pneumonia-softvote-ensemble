# Test-set selection audit (not our result; see the paper's Discussion)

- Best three of six models picked on test, per seed: 85.90, 86.86, 85.42 %; mean 86.06 %
- Paper ensemble, class weights tuned on test, per seed: 88.62, 89.74, 89.26 %; mean 89.21 %
- Everything picked on test (subset, TTA, class weights, seed): 90.06 % (seed 1, vgg16 + resnet50 + densenet121 + xception + efficientnetv2s, TTA True)
- Image-level 80/20 split, test images whose key is also in training: 39.6 % (sd 1.1, 20 random splits)
