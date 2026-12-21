# this recipe's compile units with arch-specific instructions (block-scaled FP8 MMA, STBL_PF_FAST=4's routed experts): built for the a
# target (stbl/Makefile, ARCHA_SRCS)
ARCHA_SRCS += models/deepseek_v41/kernels_pftcx.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfmx8.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pftcx2.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfmx8w.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfw16.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfmx8d.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfkxr.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfattn2.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfattn3.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfidx4.cu
ARCHA_SRCS += models/deepseek_v41/kernels_pfattn4.cu
