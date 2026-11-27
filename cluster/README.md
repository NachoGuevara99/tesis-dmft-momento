# cluster

Lanzadores de SLURM para correr los scripts del repositorio en una GPU. Son
opcionales: cada script también corre directamente con `python`.

| script | entorno | para |
|---|---|---|
| `jax_job.sh` | `tesis-jax` | `chapter4_dmft_vs_networks/compare.py`, `linear.py`, `chapter7_short_times/psi_theory.py`, `measure_network.py` |
| `pytorch_job.sh` | `tesis-pytorch` | `chapter5_phase_diagrams/phase_diagram.py`, `lazy_line.py` |

Cada uno recibe el script y sus argumentos, y se lanza desde la raíz del
repositorio:

```bash
sbatch cluster/jax_job.sh chapter4_dmft_vs_networks/compare.py --dataset cifar10 --gamma 1 \
    --taus 1 --cs 1 --kernels all --out results/dmft_vs_networks/cifar10_g1/tau1_c1
```

La partición (`h100`), la memoria y el tiempo máximo están puestos para el cluster
en el que se corrió la tesis; en otro cluster hay que ajustar las líneas
`#SBATCH`. Cada trabajo escribe `slurm-<nombre>-<id>.out` y `.err` en la carpeta
desde la que se lanzó.

Los barridos de la tesis son un trabajo por corrida. Por ejemplo, los diez casos del
Cap. 4 con `gamma = 1`:

```bash
for tc in "0 0" "1 0" "1 1" "1 5" "2 0" "2 1" "2 5" "5 0" "5 1" "5 5"; do
  set -- $tc
  sbatch cluster/jax_job.sh chapter4_dmft_vs_networks/compare.py --dataset cifar10 --gamma 1 \
      --taus $1 --cs $2 --kernels all --out results/dmft_vs_networks/cifar10_g1/tau$1_c$2
done
```

los pedazos de un diagrama de fases del Cap. 5:

```bash
for k in 0 1 2; do
  sbatch cluster/pytorch_job.sh chapter5_phase_diagrams/phase_diagram.py --N 64 --nonlin tanh \
      --c 0 --tau 1 --dt 0.1 --eta_exp -10 10 41 --gamma_exp -5 5 21 --T_steps 5000 \
      --chunk $k --n_chunks 3 --out results/diagrams/tanh/tau1_c0/N64
done
```

y las corridas de un punto del Cap. 7, de 64 semillas cada una:

```bash
P=results/short_times/cifar10/g0.001/N4000/tau1_c1
for k in 0 1 2 3; do
  sbatch cluster/jax_job.sh chapter7_short_times/measure_network.py --dataset cifar10 --N 4000 \
      --cs 1 --taus 1 --gamma 1e-3 --eta 1e-6 --seeds 64 --seed0 $((64 * k)) \
      --out $P/run_$(printf %02d $k)
done
```

Los parámetros de cada corrida están en las secciones de los README de cada
carpeta.
