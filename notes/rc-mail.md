# Draft mail to Research Computing (d4075, d4078)

Opened in Thunderbird on 2026-12-31 for the study owner to send; not sent by an agent.
To: rchelp@northeastern.edu
Subject: Explorer: CUDA fails to start (cuInit 999) on d4075 and d4078

```text
Hello Research Computing team,

CUDA does not start on two RTX PRO 6000 Blackwell nodes in the sharing partition, d4075 and d4078. nvidia-smi lists the GPU, but cuInit() returns 999 and the device count is 0.

Evidence (my user: yu.k1):
- Job 13172697 on d4075, about 01:57 UTC on 2027-01-01: GPU-9800510a-1878-272d-3e3e-2b479efed658, cuInit 999, count 0
- Job 13172698 on d4078, same time: GPU-01cf4289-25c5-eb39-fac1-bf02151a445c, cuInit 999, count 0
- Job 13170633 on d4075: opening /dev/nvidia-uvm fails with EIO
- Earlier jobs with the same cuInit 999 on these nodes: 13168957, 13169897, 13171951, 13171952

To reproduce:
sbatch -p sharing -w d4075 --gres=gpu:rtx6000:1 -c 1 --mem=4G -t 5 --wrap "python3 -c 'import ctypes; print(ctypes.CDLL(\"libcuda.so.1\").cuInit(0))'"

Could you please check these two nodes (for example the nvidia_uvm module, or a reboot)? The only other RTX PRO 6000 node in sharing, d4074, often has all of its CPUs allocated, so jobs that need this GPU wait a long time.

Thank you,
Kun Yu
```
