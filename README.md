## 环境安装
git clone https://github.com/Jskyer/explore-quarot.git<br>
cd QuaRot<br>
pip install --pre torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 --index-url https://download.pytorch.org/whl/cu128<br>
pip install -r requirements.txt<br>
python setup.py build_ext --inplace<br>

## 添加或修改的代码位置
QuaRot/test/test_quarot.py<br>
QuaRot/e2e/quantized_llama/modeling_llama.py<br>


## Citation 

The full citation is

```
@article{ashkboos2024quarot,
  title={QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs},
  author={Ashkboos, Saleh and Mohtashami, Amirkeivan and Croci, Maximilian L and Li, Bo and Jaggi, Martin and Alistarh, Dan and Hoefler, Torsten and Hensman, James},
  journal={arXiv preprint arXiv:2404.00456},
  year={2024}
}
```
