#!/bin/bash
#PBS -l nodes=2:ppn=8
#PBS -N MPI_MultiNode
#PBS -j oe
#PBS -V

cd $PBS_O_WORKDIR

echo "=== Nodes ==="
cat $PBS_NODEFILE

/usr/local/bin/mpirun -np 4 -machinefile $PBS_NODEFILE $PBS_O_WORKDIR/main
