| Backbone | Family | Internal acc. | External acc. | P internal | P external | Ext. - int. | 95% CI | Folds positive |
|---|---|---|---|---|---|---|---|---|
| ResNet-50 | Grad-CAM, layer4 | 0.9984 | 0.9167 | 0.085 | 0.162 | +0.077 | [+0.068, +0.096] | 5/5 folds |
| ResNet-50 | Occlusion, 28 px window, 28 px stride | 0.9984 | 0.9167 | 0.025 | 0.112 | +0.088 | [+0.076, +0.098] | 5/5 folds |
| ResNet-50 | Integrated gradients, zero baseline, 32 steps | 0.9984 | 0.9167 | 0.100 | 0.091 | -0.009 | [-0.030, +0.012] | 1/5 folds |
| ConvNeXt-T | Grad-CAM, layer4 | 0.9981 | 0.9333 | 0.163 | 0.207 | +0.044 | [+0.031, +0.058] | 5/5 folds |
| ViT-B/16 | Integrated gradients, zero baseline, 32 steps | 0.9965 | 0.9500 | 0.073 | 0.059 | -0.014 | [-0.034, +0.006] | 1/5 folds |
| ConvNeXt-T | Integrated gradients, zero baseline, 32 steps | 0.9981 | 0.9333 | 0.062 | 0.102 | +0.040 | [+0.013, +0.066] | 5/5 folds |
| Swin-T | Grad-CAM, layer4 | 0.9979 | 0.9367 | 0.062 | 0.134 | +0.072 | [+0.048, +0.096] | 5/5 folds |
| UNI, frozen probe | Integrated gradients, zero baseline, 32 steps | 1.0000 | 0.9343 | 0.002 | -0.014 | -0.016 | [-0.043, +0.012] | single fold |
| Phikon-v2, frozen probe | Integrated gradients, zero baseline, 32 steps | 1.0000 | 0.9293 | 0.034 | 0.012 | -0.022 | [-0.046, +0.005] | single fold |
