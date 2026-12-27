# Running GAOT-old on the IITM AQUA cluster (GPU)

AQUA uses **PBS** (`qsub`), host `aqua.iitm.ac.in`, GPU queue `gpuq` (Tesla V100).

## 0. Prerequisites already handled locally
The 4 missing source files (`attn.py`, `geoembed.py`, `segment_csr.py`, `activation.py`)
and the `breakpoint()` fix are already in this local copy. Just transfer THIS folder.

## 1. Upload the code
Zip `C:\GAOT-old` and upload it via the SSH Secure File Transfer window, then unzip on
AQUA, e.g. into:  `/lfs/usrhome/btech/<user>/gaot_run/GAOT-old/`

## 2. Upload the dataset
Upload `C:\Ml_Tutorials\GAOT\datasets\time_indep\Poisson-Gauss.nc` (375 MB) to:
`<project>/datasets/time_indep/Poisson-Gauss.nc`
(matches `base_path: "datasets/time_indep/"` in the GPU config).

## 3. Build the environment (one time, on a LOGIN node)
    bash aqua/setup_aqua_env.sh
(or run its lines manually). This creates a conda env `gaot` with torch 2.5.1+cu121
and torch_scatter.

## 4. Submit the GPU job
    cd <project root>          # the folder containing main.py
    qsub aqua/gaot_poisson.cmd

## 5. Monitor
    qstat -u <user>            # job status
    tail -f gaot_poisson.log   # live output

The first lines of the log should show `cuda available: True` and a V100 device name.
If it says `False` / "driver too old (11040)", the libcuda fix in gaot_poisson.cmd
did not apply — check that the `module load cuda12.1` and the `cuda_driver_fix` block
ran before python.

## Notes
- Edit `config/examples/time_indep/poisson_gauss_gpu.json` to change epochs / sizes.
- `qdel <jobid>` to cancel a job.
- Paste into the SSH Secure Shell window with Shift+Insert (Ctrl+V does not work).
