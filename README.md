# Rot-E ASISR
Code of "Rotation Equivariant Arbitrary-scale Image Super-Resolution"  

    configs\             : Folder for Storing Configuration Files
    datasets\            : Codes for reading samples for different datasets
    exampleImage\        : An example image for conducting equivariance observation experiments
    models\              : Code of different rotataion equivariant encoders and INRs
    EQ_Observe.py        : Code for conducting equivariance observation experiments
    test.py              : Code for testing the trained models 
    test_swin.py         : Code for testing the trained models whose encoder is swinIR method 
    train.py             : Code for training the ASISR models
    utils.py             : Code of functions that may be utilized
    Supplementary Material.pdf: Supplementary Material
    
    
We make efforts to construct a rotation equivariant ASISR method in this study. Specifically, we elaborately redesign basic architectures of INR and encoder modules, incorporating intrinsic rotation equivariance capabilities beyond those of conventional ASISR networks. Through such amelioration, the ASISR task can, for the first time, be implemented with end-to-end rotational equivariance maintained from input to output throughout the network flow.

<p align = "center">  
    <img src="https://github.com/XieQi2015/ImageFolder/blob/master/EQ-ASISR/Fig2.png"/>
</p>

<p align = "center">  
Figure 1. Illustration of overall rotation equivariant arbitrary-scale image super-resolution
</p>


The experimental resutls on two typical framework, ESDR-LIIF and Swin-LTE  (representing the most basic and SOTA ASISR, respectively ), are as follows:

<p align = "center">  
<img src="https://github.com/XieQi2015/ImageFolder/blob/master/EQ-ASISR/all.gif"  width="700" />
</p>

<p align = "center">  
Figure 2. Illustration of the arbitrary-scale image super-resolution performance of two typical competing ASISR methods as well as their Rot-E ameliorations, including EDSR+LIIF (with relatively simple encoder+INR modules) and SwinIR+LTE (with relatively complex encoder+INR modules).
</p>

The capability of the proposed framework in keeping the rotation symmetry can be observed from the following figures. 

<p align = "center">  
<img src="https://github.com/XieQi2015/ImageFolder/blob/master/EQ-ASISR/Liif_2_iteration.gif"  width="700" />
</p>

<p align = "center">  
Figure 3. Illustration of the output local implicit image function obtained by LIIF and LIIF enhanced with the proposed method (LIIF-EQ) with different training epoches. It can be observed that the proposed LIFF-EQ consistently maintains the rotational symmetry characteristics of the data across different training epoches, whereas the original LIIF method does not.
</p>

<p align = "center">  
<img src="https://github.com/XieQi2015/ImageFolder/blob/master/EQ-ASISR/Liif_rotaion.gif"  width="700" />
</p>

<p align = "center">  
Figure 4. Illustration of the output local implicit image function obtained by LIIF and LIIF enhanced with the proposed method (LIIF-EQ) with 20 training epoches. It can be observed that the implicit function obtained by the proposed LIIF-EQ can stably rotate with the rotation of the input, whereas LIIF cannot.
</p>




**Usage:**    

Examples for training the proposed methods:

    # Train LIIF and LIIF-EQ
    python train.py --config configs/train-div2k/train-edsr-baseline-liif.yaml
    python train.py --config configs/train-div2k/train-edsr-baseline-liif-EQ.yaml

    # Train OPE and OPE-EQ
    python train.py --config configs/train-div2k/train-edsr-baseline-ope.yaml
    python train.py --config configs/train-div2k/train-edsr-baseline-ope-EQ.yaml

    # Train LTE and LTE-EQ
    python train.py --config configs/train-div2k/train-edsr-baseline-lte.yaml
    python train.py --config configs/train-div2k/train-edsr-baseline-lte-EQ.yaml

Examples for conducting equivariance observation experiments

    # Observe the equivariance of LIIF and LIIF-EQ
    python EQ_Observe.py  --config configs/observation/Observe-edsr-baseline-liif.yaml
    python EQ_Observe.py  --config configs/observation/Observe-edsr-baseline-liif-EQ.yaml

    # Observe the equivariance of OPE and OPE-EQ
    python EQ_Observe.py  --config configs/observation/Observe-edsr-baseline-ope.yaml
    python EQ_Observe.py  --config configs/observation/Observe-edsr-baseline-ope-EQ.yaml

    # Observe the equivariance of LTE and LTE-EQ
    python EQ_Observe.py  --config configs/observation/Observe-edsr-baseline-lte.yaml
    python EQ_Observe.py  --config configs/observation/Observe-edsr-baseline-lte-EQ.yaml

    # Observe the equivariance of swinIR based LIIF and LIIF-EQ
    python EQ_Observe.py  --config configs/observation/Observe-swinir-lte.yaml
    python EQ_Observe.py  --config configs/observation/Observe-swinir-lte-EQ.yaml

The output image of equivariance observation experiments would be like:

<p align = "center">  
<img src="https://github.com/XieQi2015/ImageFolder/blob/master/EQ-ASISR/EqExample_lte.png"  width="700" />
</p>

<p align = "center">  
Figure 5. Illustration of the output images of original and its rotation-equivariant improvement (p16 rotation equivariant), when the network is randomly initialized with out any training.
</p>

## GIR + EDSR + LIIF

The GIR path is independent of the original RGB and Rot-E entrypoints. It
encodes each RGB channel with one shared frozen FNO, packs the three complex
Beltrami fields as six real/imaginary channels, applies `edsr-baseline +
liif_old`, and decodes the predicted field with a CPU/SciPy Beltrami solver.
Generated OT data and checkpoints must stay outside this repository.

### 1. Build the exact-OT data backend

```bash
cmake -S /root/gir/OT-Semi-SR/OT_11_06_2020 \
      -B /tmp/gir-ot-build -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/gir-ot-build -j
```

The expected executable is `/tmp/gir-ot-build/bin/OT`. This build is
read-only with respect to `/root/gir`.

### 2. Prepare RGB-channel DIV2K supervision

```bash
python tools/gir/prepare_ot_dataset.py \
  --image-dir /root/Data/DIV2K_train_HR \
  --output-dir /root/Data/GIR_DIV2K_OT \
  --backend external \
  --ot-root /tmp/gir-ot-build \
  --ot-executable bin/OT \
  --sizes 48,64,96,128,192 \
  --patches-per-image 5 \
  --skip-existing
```

The manifest records a fixed image-level train/validation split, channel
means, exact-OT failures, and normalized mesh paths. Failed batches are
retried twice by default.

### 3. Train and validate the shared FNO

```bash
python train_gir_fno.py --config configs/gir/fno-div2k-rgb.yaml
python tools/gir/validate_fno.py \
  --checkpoint /root/checkpoints/gir_fno_div2k_rgb/best.pt \
  --split val
```

Do not proceed to LIIF training until validation shows acceptable mesh,
Beltrami, and image-recovery errors with `mu_max_abs < 1`. The synthetic
smoke path only checks execution and checkpoint reload:

```bash
python train_gir_fno.py --config configs/gir/fno-div2k-rgb.yaml --smoke
```

### 4. Train and test GIR-LIIF

Set `fno_checkpoint` in
`configs/train-div2k/train-edsr-baseline-liif-gir.yaml`, or pass it directly:

```bash
python train_gir.py \
  --config configs/train-div2k/train-edsr-baseline-liif-gir.yaml \
  --fno-checkpoint /root/checkpoints/gir_fno_div2k_rgb/best.pt

python test_gir.py \
  --config configs/test/test-div2k-4-gir.yaml \
  --model ./save/_train-edsr-baseline-liif-gir/epoch-best.pth
```

Testing reports PSNR/SSIM, mu L1, FNO round-trip MSE, estimated-mass error,
invalid mu/grid ratios, runtime, and peak CUDA memory. `--save-rgb`,
`--save-mu`, and `--save-mesh` retain intermediate outputs.

### Regression tests

```bash
python -m unittest discover -s tests -v
```

The production `measure_eps` is `1e-6` in data preparation, FNO training,
GIR encoding, and recovery. A checkpoint trained with a different value must
use that same value throughout the downstream configuration.

    
