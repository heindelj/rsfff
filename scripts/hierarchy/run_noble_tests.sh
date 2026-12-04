#!/bin/sh
# after the noble-gas pieces exist: leave-a-species-out and leave-an-ion-pair-out with and without the noble gases
export PYTHONPATH=/home/claude/ext/pkgs:/home/claude/ext/bb/src OMP_NUM_THREADS=1
ION="runs/pieces_t/clusters runs/pieces_t/scans runs/pieces_t/scans_cross"
ALL="$ION runs/pieces_t/scans_noble"
COMMON="--species physical --bounded --cap 1 --exclude e2e_frames.json"
for s in K Na Li Br Cl F; do
  python pair_remainder.py $ALL $COMMON --hold-out-species $s --out runs/pair_remainder4/with_noble > runs/pair_remainder4/out_noble_$s.txt 2>&1
done
for s in Ne Ar Kr; do
  python pair_remainder.py $ALL $COMMON --hold-out-species $s --out runs/pair_remainder4/with_noble > runs/pair_remainder4/out_noble_$s.txt 2>&1
done
python pair_remainder.py $ALL $COMMON --out runs/pair_remainder4/with_noble > runs/pair_remainder4/out_noble_final.txt 2>&1
python pair_remainder.py $ALL $COMMON --cv --cv-ions --out runs/pair_remainder4/with_noble > runs/pair_remainder4/out_noble_cv.txt 2>&1
