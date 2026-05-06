#!/bin/bash
#SBATCH --nodes=1
#SBATCH --tasks=1
#SBATCH --time=150:00:00
#SBATCH --job-name=feat_ext_emory
#SBATCH --mem=16G
#SBATCH --partition=c96-m768
#SBATCH --mail-type=end
#SBATCH --mail-type=fail
#SBATCH -o results/feat_ext_emory.txt

#====================================#

export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:/users/user/software/openslide-linux/

sh run_process_io_data_cirrostratus.sh /opt/MATLAB/MATLAB_Runtime/R2024a 'cohort_d' '/group/groupX/user/cohort_d/' '.ndpi' '/scratch/user/data/io/emory/' 'lymp_svm_matlab_wsi.mat' 1
