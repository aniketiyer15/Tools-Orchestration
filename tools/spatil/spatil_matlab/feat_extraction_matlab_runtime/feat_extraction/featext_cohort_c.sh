#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --time=150:00:00
#SBATCH --job-name=nuc_seg_uh
#SBATCH --mem=16G
#SBATCH --partition=c96-m768
#SBATCH --mail-type=end
#SBATCH --mail-type=fail
#SBATCH -o results/nucseg_io_uh.txt

#====================================#

#export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/users/user/software/openslide-linux/

sh run_process_io_data_cirrostratus.sh /opt/MATLAB/MATLAB_Runtime/R2024a 'cohort_c' '/group/groupX/user/cohort_c/' '.tif' '/scratch/user/data/io/uh/' 'lymp_svm_matlab_wsi.mat'
