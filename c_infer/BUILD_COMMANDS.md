# Experiment commands

## Baseline build

```powershell
nvcc .\c_infer\infer.c -o infer.exe
```

## Fused build

```powershell
nvcc .\c_infer\infer.c -o infer-fused.exe -DPLANES_FUSED=1 
```

## Full + float32: baseline/fused

```powershell
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\full_float.bin
```

## Fact + float32: baseline/fused

```powershell
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank4_float.bin --rank 4
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank8_float.bin --rank 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank16_float.bin --rank 16
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank24_float.bin --rank 24
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank32_float.bin --rank 32
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank48_float.bin --rank 48
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank64_float.bin --rank 64
```

## Full + int8: baseline и fused

```powershell
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\full_int8.bin --weight-bits 8
```

## Fact + int8: baseline и fused

```powershell
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank4_int8.bin --rank 4 --weight-bits 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank8_int8.bin --rank 8 --weight-bits 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank16_int8.bin --rank 16 --weight-bits 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank24_int8.bin --rank 24 --weight-bits 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank32_int8.bin --rank 32 --weight-bits 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank48_int8.bin --rank 48 --weight-bits 8
python .\c_infer\convert_weights.py F:\code\Cuda-NN-project\planes\runs\model_planes.bin .\c_infer\rank64_int8.bin --rank 64 --weight-bits 8
```

## Full test commands list

```powershell
.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-int8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-4.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-4-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-4.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-4-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-4-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-4-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-4-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-4-int8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-8-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-8-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-8-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-8-int8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-16.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-16-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-16.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-16-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-16-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-16-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-16-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-16-int8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-24.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-24-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-24.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-24-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-24-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-24-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-24-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-24-int8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-32.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-32-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-32.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-32-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-32-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-32-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-32-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-32-int8-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-48.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-48-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-48.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-48-infer-f.csv

.\infer.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-48-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-48-int8-infer.csv
.\infer-f.exe F:\code\Cuda-NN-project\planes\runs\model_planes-c-rank-48-int8.bin F:\code\Cuda-NN-project\data\planes_test.bin .\output\c_infer\matrix\model_planes-c-rank-48-int8-infer-f.csv

```