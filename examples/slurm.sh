#!/bin/bash
# Example Slurm job: one MPI rank per GPU on two nodes with four GPUs each.
# Adjust the partition/account lines, module names and paths for your cluster.
#SBATCH --job-name=vistrum
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=4
#SBATCH --gpus-per-node=4
#SBATCH --cpus-per-task=8
#SBATCH --time=04:00:00
# Send SIGTERM 5 minutes before the time limit: the run stops at its next
# check and writes results and a checkpoint (exit code 4).
#SBATCH --signal=TERM@300

# module load openmpi cuda        # names differ between clusters

export RAYON_NUM_THREADS=$SLURM_CPUS_PER_TASK
srun vistrum run model.toml -o results --checkpoint-every 20000

# To continue an interrupted run, submit again with, for example:
#   srun vistrum run model.toml -o results --restart results/checkpoints/02_excavate_step180000
